//! Where traces are compiled: on the emulation thread, or on background
//! threads so compiling never holds up emulation.
//!
//! A trace is equivalent to interpreting it, so when its code arrives makes
//! no difference to the run, only to its speed. The worker sees decoded
//! instructions only, never guest memory.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, Sender, TryRecvError, channel};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use super::JitConfig;
use super::decode::Trace;
use super::emit::{Compiler, Stubs, TraceFn};

pub(super) struct Request {
    idx: u32,
    trace: Trace,
    /// The address of the trace's links.
    links: usize,
}

pub(super) struct Done {
    idx: u32,
    code: Result<usize, String>,
    seconds: f64,
}

pub enum Translator {
    Here(Box<Compiler>),
    Worker {
        requests: Option<Sender<Request>>,
        done: Receiver<Done>,
        threads: Vec<JoinHandle<()>>,
        /// Set when the JIT goes: the workers drop what is still queued.
        stop: Arc<AtomicBool>,
        /// Traces the workers have finished, and those taken from them.
        finished: Arc<AtomicUsize>,
        taken: usize,
    },
}

/// A trace's compiled code, or why it has none.
pub struct Compiled {
    pub idx: u32,
    pub code: TraceFn,
    pub seconds: f64,
}

impl Translator {
    /// `config.workers` worker threads, or none: compile on the emulation
    /// thread.
    pub fn new(config: &JitConfig, stubs: Stubs) -> Result<Translator, String> {
        let workers = config.workers;
        if workers == 0 {
            return Ok(Translator::Here(Box::new(Compiler::new(config, stubs)?)));
        }

        let (requests, inbox) = channel::<Request>();
        let inbox = Arc::new(Mutex::new(inbox));
        let (outbox, done) = channel::<Done>();
        let stop = Arc::new(AtomicBool::new(false));
        let finished = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::with_capacity(workers);
        for n in 0..workers {
            let inbox = inbox.clone();
            let outbox = outbox.clone();
            let stopped = stop.clone();
            let finishing = finished.clone();
            let config = config.clone();
            let thread = std::thread::Builder::new()
                .name(format!("reflexe-jit{n}"))
                .spawn(move || {
                    let mut compiler = Compiler::new(&config, stubs);
                    // One worker waits on the queue at a time; the lock is
                    // held only while taking a request.
                    let next = || inbox.lock().ok()?.recv().ok();
                    while let Some(r) = next() {
                        if stopped.load(Ordering::Relaxed) {
                            break;
                        }
                        let start = Instant::now();
                        let code = match &mut compiler {
                            Ok(c) => c.compile(&r.trace, r.links).map(|f| f as usize),
                            Err(e) => Err(e.clone()),
                        };
                        let done = Done {
                            idx: r.idx,
                            code,
                            seconds: start.elapsed().as_secs_f64(),
                        };
                        if outbox.send(done).is_err() {
                            break;
                        }
                        finishing.fetch_add(1, Ordering::Release);
                    }
                    // The compiler, and the code it made, go only once the
                    // JIT has stopped asking: no trace can run after this.
                    drop(compiler);
                })
                .map_err(|e| e.to_string())?;
            threads.push(thread);
        }
        Ok(Translator::Worker {
            requests: Some(requests),
            done,
            threads,
            stop,
            finished,
            taken: 0,
        })
    }

    /// Compile trace `idx`. Code made here comes back at once; a worker's
    /// comes back from [`Translator::poll`].
    pub fn submit(&mut self, idx: u32, trace: Trace, links: usize) -> Option<Compiled> {
        match self {
            Translator::Here(c) => {
                let start = Instant::now();
                let code = c
                    .compile(&trace, links)
                    .unwrap_or_else(|e| panic!("JIT failed to compile a trace: {e}"));
                Some(Compiled {
                    idx,
                    code,
                    seconds: start.elapsed().as_secs_f64(),
                })
            }
            Translator::Worker { requests, .. } => {
                let sent = requests
                    .as_ref()
                    .is_some_and(|tx| tx.send(Request { idx, trace, links }).is_ok());
                assert!(sent, "the JIT worker stopped");
                None
            }
        }
    }

    /// Whether finished code is waiting: one relaxed load.
    #[inline(always)]
    pub fn ready(&self) -> bool {
        match self {
            Translator::Here(_) => false,
            Translator::Worker {
                finished, taken, ..
            } => finished.load(Ordering::Relaxed) != *taken,
        }
    }

    /// Code the worker has finished.
    pub fn poll(&mut self) -> Vec<Compiled> {
        let Translator::Worker { done, taken, .. } = self else {
            return Vec::new();
        };
        let mut out = Vec::new();
        loop {
            match done.try_recv() {
                Ok(d) => {
                    *taken += 1;
                    let code = d
                        .code
                        .unwrap_or_else(|e| panic!("JIT failed to compile a trace: {e}"));
                    // The worker keeps its code until the JIT is dropped.
                    let code = code as TraceFn;
                    out.push(Compiled {
                        idx: d.idx,
                        code,
                        seconds: d.seconds,
                    });
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => panic!("the JIT workers stopped"),
            }
        }
        out
    }
}

impl Drop for Translator {
    fn drop(&mut self) {
        if let Translator::Worker {
            requests,
            threads,
            stop,
            ..
        } = self
        {
            stop.store(true, Ordering::Relaxed);
            requests.take();
            for t in threads.drain(..) {
                let _ = t.join();
            }
        }
    }
}
