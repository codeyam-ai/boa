use crate::{TestAction, run_test_actions};
use boa_macros::js_str;

/// `DisposableStack` disposes deferred callbacks in reverse order and only once.
#[test]
fn disposable_stack_disposes_in_reverse_order_once() {
    run_test_actions([
        TestAction::run(
            "var log = []; var s = new DisposableStack();
             s.defer(() => log.push(1)); s.defer(() => log.push(2));
             s.dispose(); s.dispose();",
        ),
        TestAction::assert_eq("log.join()", js_str!("2,1")),
        TestAction::assert("s.disposed"),
    ]);
}

/// `move()` transfers the resources to a new stack and disposes the original.
#[test]
fn disposable_stack_move_transfers_resources() {
    run_test_actions([
        TestAction::run(
            "var log = []; var a = new DisposableStack(); a.defer(() => log.push('x'));
             var b = a.move();",
        ),
        TestAction::assert("a.disposed && !b.disposed"),
        TestAction::assert_eq("log.length", 0),
        TestAction::run("b.dispose()"),
        TestAction::assert_eq("log.join()", js_str!("x")),
    ]);
}

/// Using a disposed stack is a `ReferenceError`.
#[test]
fn disposed_stack_rejects_new_resources() {
    run_test_actions([TestAction::assert(
        "var s = new DisposableStack(); s.dispose();
         try { s.defer(() => {}); false } catch (e) { e instanceof ReferenceError }",
    )]);
}

/// A throwing disposer while another throws chains them in a `SuppressedError`.
#[test]
fn throwing_disposers_chain_suppressed_errors() {
    run_test_actions([TestAction::assert(
        "var s = new DisposableStack();
         s.defer(() => { throw new Error('first'); });
         s.defer(() => { throw new Error('second'); });
         try { s.dispose(); false } catch (e) {
           e instanceof SuppressedError && e.error.message === 'first'
             && e.suppressed.message === 'second'
         }",
    )]);
}

/// `using` declarations dispose at block exit, including on `break`.
#[test]
fn using_declaration_disposes_on_block_exit() {
    run_test_actions([
        TestAction::run(
            "var log = [];
             for (var i = 0; i < 2; i++) {
               using r = { [Symbol.dispose]() { log.push('d' + i); } };
               log.push('b' + i);
               if (i === 1) break;
             }",
        ),
        TestAction::assert_eq("log.join()", js_str!("b0,d0,b1,d1")),
    ]);
}

/// `AsyncDisposableStack.disposeAsync` awaits async disposers in reverse order.
#[test]
fn async_disposable_stack_awaits_disposers() {
    run_test_actions([
        TestAction::run(
            "var log = []; var s = new AsyncDisposableStack();
             s.defer(async () => log.push(1)); s.defer(async () => log.push(2));
             s.disposeAsync().then(() => log.push('done'));",
        ),
        TestAction::inspect_context(|ctx| {
            ctx.run_jobs().expect("jobs run");
        }),
        TestAction::assert_eq("log.join()", js_str!("2,1,done")),
    ]);
}

/// `await using` in an async function awaits `Symbol.asyncDispose` before returning,
/// keeping the block's completion.
#[test]
fn await_using_awaits_async_disposer() {
    run_test_actions([
        TestAction::run(
            "var log = [];
             async function f() {
               { await using r = { async [Symbol.asyncDispose]() { log.push('disposed'); } };
                 log.push('body'); }
               log.push('after');
               return 'ret';
             }
             f().then(v => log.push(v));",
        ),
        TestAction::inspect_context(|ctx| {
            ctx.run_jobs().expect("jobs run");
        }),
        TestAction::assert_eq("log.join()", js_str!("body,disposed,after,ret")),
    ]);
}
