use std::fmt::{self, Display};

use boa_gc::{Finalize, Trace};
use boa_string::JsString;
use thin_vec::ThinVec;

use super::source_info::{NativeSourceInfo, SourceInfo};

#[derive(Debug, Default, Clone, Trace, Finalize)]
pub(crate) struct Backtrace {
    // SAFETY: Nothing in `ShadowEntry` requires trace, so this is safe.
    #[unsafe_ignore_trace]
    stack: ThinVec<ShadowEntry>,
}

impl Backtrace {
    pub(crate) fn iter(&self) -> impl DoubleEndedIterator<Item = &ShadowEntry> {
        self.stack.iter()
    }
}

#[derive(Debug, Clone, Trace, Finalize)]
pub(crate) enum ErrorStack {
    Position(#[unsafe_ignore_trace] ShadowEntry),
    Backtrace(#[unsafe_ignore_trace] Backtrace),
}

impl ErrorStack {
    pub(crate) fn backtrace(&self) -> Option<&Backtrace> {
        match self {
            Self::Backtrace(bt) => Some(bt),
            Self::Position(_) => None,
        }
    }

    pub(crate) fn position(&self) -> Option<&ShadowEntry> {
        match self {
            Self::Position(position) => Some(position),
            Self::Backtrace(bt) => bt.iter().next(),
        }
    }

    pub(crate) fn is_backtrace(&self) -> bool {
        matches!(self, Self::Backtrace(_))
    }
}

#[derive(Debug, Clone)]
pub(crate) enum ShadowEntry {
    Native {
        function_name: Option<JsString>,
        source_info: NativeSourceInfo,
    },
    Bytecode {
        pc: u32,
        source_info: SourceInfo,
    },
}

impl ShadowEntry {
    /// Create a display wrapper for this entry.
    ///
    /// # Arguments
    ///
    /// * `show_function_name` - Whether to include the function name in the output.
    pub(crate) fn display(&self, show_function_name: bool) -> DisplayShadowEntry<'_> {
        DisplayShadowEntry {
            entry: self,
            show_function_name,
        }
    }
}

/// Helper struct to format a shadow entry for display.
pub(crate) struct DisplayShadowEntry<'a> {
    entry: &'a ShadowEntry,
    show_function_name: bool,
}

impl Display for DisplayShadowEntry<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.entry {
            ShadowEntry::Native {
                function_name,
                source_info,
            } => {
                if self.show_function_name {
                    if let Some(function_name) = function_name {
                        write!(f, "{}", function_name.to_std_string_escaped())?;
                    } else {
                        f.write_str("<anonymous>")?;
                    }
                }

                if let Some(loc) = source_info.as_location() {
                    write!(
                        f,
                        " (native at {}:{}:{})",
                        loc.file(),
                        loc.line(),
                        loc.column()
                    )?;
                } else {
                    f.write_str(" (native)")?;
                }
            }
            ShadowEntry::Bytecode { pc, source_info } => {
                if self.show_function_name {
                    let has_function_name = !source_info.function_name().is_empty();
                    if has_function_name {
                        write!(f, "{}", source_info.function_name().to_std_string_escaped())?;
                    } else {
                        f.write_str("<main>")?;
                    }
                }
                f.write_str(" (")?;

                source_info.map().path().fmt(f)?;

                if let Some(position) = source_info.map().find(*pc) {
                    write!(
                        f,
                        ":{}:{}",
                        position.line_number(),
                        position.column_number()
                    )?;
                } else {
                    f.write_str(":?:?")?;
                }
                f.write_str(")")?;
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
struct NativeShadowEntry {
    /// `vm.frames.len()` at the moment this native frame was pushed (dummy frame at index 0
    /// included), so this native frame sits immediately above `frames[frame_depth - 1]`.
    frame_depth: usize,
    caller_pc: u32,
    function_name: Option<JsString>,
    source_info: NativeSourceInfo,
}

#[derive(Debug, Default, Clone)]
pub(crate) struct ShadowStack {
    /// Only native (Rust) call frames are recorded eagerly; JS bytecode frames are
    /// reconstructed lazily from `vm.frames[1..]` on error/backtrace capture, avoiding
    /// per-JS-call `SourceInfo` clones and stack writes on the hot call path.
    natives: ThinVec<NativeShadowEntry>,
}

impl ShadowStack {
    pub(crate) fn push_native(
        &mut self,
        frame_depth: usize,
        last_pc: u32,
        function_name: JsString,
        native_source_info: NativeSourceInfo,
    ) {
        let last_pc = last_pc.saturating_sub(1);
        if let Some(top) = self.natives.last_mut()
            && top.frame_depth == frame_depth
        {
            top.source_info = native_source_info;
        }
        self.natives.push(NativeShadowEntry {
            frame_depth,
            caller_pc: last_pc,
            function_name: Some(function_name),
            source_info: native_source_info,
        });
    }

    pub(crate) fn pop_native(&mut self) {
        self.natives.pop();
    }

    fn materialize(
        &self,
        frames: &[super::CallFrame],
        last_pc: Option<u32>,
    ) -> ThinVec<ShadowEntry> {
        let bytecode_count = frames.len().saturating_sub(1);
        let mut out = ThinVec::with_capacity(bytecode_count + self.natives.len());
        let mut nat_idx = 0;

        // Emit any native frames pushed before the first bytecode frame (frame_depth <= 1).
        while nat_idx < self.natives.len() && self.natives[nat_idx].frame_depth <= 1 {
            let nat = &self.natives[nat_idx];
            out.push(ShadowEntry::Native {
                function_name: nat.function_name.clone(),
                source_info: nat.source_info,
            });
            nat_idx += 1;
        }

        for (offset, frame) in frames.iter().skip(1).enumerate() {
            let depth = offset + 2; // frames.len() when this frame is on top
            let pc = if offset + 1 == bytecode_count {
                last_pc.unwrap_or(frame.pc).saturating_sub(1)
            } else {
                frame.pc.saturating_sub(1)
            };
            out.push(ShadowEntry::Bytecode {
                pc,
                source_info: frame.code_block().source_info.clone(),
            });

            while nat_idx < self.natives.len() && self.natives[nat_idx].frame_depth == depth {
                let nat = &self.natives[nat_idx];
                if let Some(ShadowEntry::Bytecode { pc: entry_pc, .. }) = out.last_mut() {
                    *entry_pc = nat.caller_pc;
                }
                out.push(ShadowEntry::Native {
                    function_name: nat.function_name.clone(),
                    source_info: nat.source_info,
                });
                nat_idx += 1;
            }
        }

        while nat_idx < self.natives.len() {
            let nat = &self.natives[nat_idx];
            out.push(ShadowEntry::Native {
                function_name: nat.function_name.clone(),
                source_info: nat.source_info,
            });
            nat_idx += 1;
        }

        out
    }

    pub(crate) fn take(&self, frames: &[super::CallFrame], n: usize, last_pc: u32) -> Backtrace {
        let full = self.materialize(frames, Some(last_pc));
        let start = full.len().saturating_sub(n);
        let mut stack = full.into_iter().skip(start).collect::<ThinVec<_>>();

        if let Some(ShadowEntry::Bytecode { pc, .. }) = stack.last_mut() {
            *pc = last_pc.saturating_sub(1);
        }
        Backtrace { stack }
    }

    pub(crate) fn take_and_push(
        &self,
        frames: &[super::CallFrame],
        n: usize,
        last_pc: u32,
        value: ShadowEntry,
    ) -> Backtrace {
        let full = self.materialize(frames, Some(last_pc));
        let start = full.len().saturating_sub(n);
        let mut stack = full
            .into_iter()
            .skip(start)
            .chain(std::iter::once(value))
            .collect::<ThinVec<_>>();

        if stack.len() >= 2 {
            let last = stack.len() - 2;
            if let Some(ShadowEntry::Bytecode { pc, .. }) = stack.get_mut(last) {
                *pc = last_pc.saturating_sub(1);
            }
        }
        Backtrace { stack }
    }

    pub(crate) fn caller_position(&self, frames: &[super::CallFrame], n: usize) -> Backtrace {
        let mut full = self.materialize(frames, None);
        // NOTE: We push the function that is currently executing, so skip the last one.
        full.pop();
        let start = full.len().saturating_sub(n);
        let stack = full.into_iter().skip(start).collect::<ThinVec<_>>();
        Backtrace { stack }
    }

    #[cfg(feature = "native-backtrace")]
    pub(crate) fn patch_last_native(&mut self, new_source_info: NativeSourceInfo) {
        let Some(top) = self.natives.last_mut() else {
            return;
        };
        top.source_info = new_source_info;
    }
}
