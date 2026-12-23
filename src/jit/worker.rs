//! Where traces are compiled: on the emulation thread, or on background
//! threads so compiling never holds up emulation.
//!
//! A trace is equivalent to interpreting it, so when its code arrives makes
//! no difference to the run, only to its speed. The worker sees decoded
//! instructions only, never guest memory.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Receiver, TryRecvError, channel};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

use super::JitConfig;
use super::decode::Trace;
use super::emit::{Compiler, Stubs, TraceFn};

/// What to compile.
pub(super) struct Request {
    pub idx: u32,
    pub trace: Arc<Trace>,
    /// The addresses of the trace's links and sites.
    pub links: usize,
    pub sites: usize,
    /// Its stepping version.
    pub steps: bool,
}

impl Request {
    fn compile(&self, c: &mut Compiler) -> Result<TraceFn, String> {
        if self.steps {
            c.compile_steps(&self.trace, self.links, self.sites)
        } else {
            c.compile(&self.trace, self.links, self.sites)
        }
    }
}

pub(super) struct Done {
    idx: u32,
    steps: bool,
    code: Result<usize, String>,
    seconds: f64,
}

/// What waits for a worker. Traces go before stepping versions, which gain
/// less and take longer to compile.
#[derive(Default)]
struct Waiting {
    traces: VecDeque<Request>,
    steps: VecDeque<Request>,
    /// Nothing more will come.
    closed: bool,
}

#[derive(Default)]
pub struct Queue {
    waiting: Mutex<Waiting>,
    came: Condvar,
}

impl Queue {
    fn push(&self, r: Request) {
        let mut w = self.waiting.lock().expect("no worker panics with it");
        if r.steps {
            w.steps.push_back(r);
        } else {
            w.traces.push_back(r);
        }
        self.came.notify_one();
    }

    /// The next request, once there is one. None when the queue closes.
    fn next(&self) -> Option<Request> {
        let mut w = self.waiting.lock().ok()?;
        loop {
            if w.closed {
                return None;
            }
            if let Some(r) = w.traces.pop_front().or_else(|| w.steps.pop_front()) {
                return Some(r);
            }
            w = self.came.wait(w).ok()?;
        }
    }

    fn close(&self) {
        if let Ok(mut w) = self.waiting.lock() {
            w.closed = true;
        }
        self.came.notify_all();
    }
}

pub enum Translator {
    Here(Box<Compiler>),
    Worker {
        requests: Arc<Queue>,
        done: Receiver<Done>,
        threads: Vec<JoinHandle<()>>,
        /// Traces the workers have finished, and those taken from them.
        finished: Arc<AtomicUsize>,
        taken: usize,
    },
}

/// A trace's compiled code, or why it has none.
pub struct Compiled {
    pub idx: u32,
    pub steps: bool,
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

        let requests = Arc::new(Queue::default());
        let (outbox, done) = channel::<Done>();
        let finished = Arc::new(AtomicUsize::new(0));
        let mut threads = Vec::with_capacity(workers);
        for n in 0..workers {
            let requests = requests.clone();
            let outbox = outbox.clone();
            let finishing = finished.clone();
            let config = config.clone();
            let thread = std::thread::Builder::new()
                .name(format!("reflexe-jit{n}"))
                .spawn(move || {
                    let mut compiler = Compiler::new(&config, stubs);
                    while let Some(r) = requests.next() {
                        let start = Instant::now();
                        let code = match &mut compiler {
                            Ok(c) => r.compile(c).map(|f| f as usize),
                            Err(e) => Err(e.clone()),
                        };
                        let done = Done {
                            idx: r.idx,
                            steps: r.steps,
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
            requests,
            done,
            threads,
            finished,
            taken: 0,
        })
    }

    /// Compile a trace. Code made here comes back at once; a worker's
    /// comes back from [`Translator::poll`].
    pub fn submit(&mut self, r: Request) -> Option<Compiled> {
        match self {
            Translator::Here(c) => {
                let start = Instant::now();
                let code = r
                    .compile(c)
                    .unwrap_or_else(|e| panic!("JIT failed to compile a trace: {e}"));
                Some(Compiled {
                    idx: r.idx,
                    steps: r.steps,
                    code,
                    seconds: start.elapsed().as_secs_f64(),
                })
            }
            Translator::Worker { requests, .. } => {
                requests.push(r);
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
                        steps: d.steps,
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
            requests, threads, ..
        } = self
        {
            // The workers drop what is still queued.
            requests.close();
            for t in threads.drain(..) {
                let _ = t.join();
            }
        }
    }
}
