use crate::{model_paths::ModelCatalogSnapshot, portrait_trace as trace};
use anyhow::{ensure, Context, Result};
use std::{
    cell::Cell,
    cmp::Reverse,
    collections::BTreeMap,
    panic::{catch_unwind, resume_unwind, AssertUnwindSafe},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc,
    },
    thread,
};

type Port = &'static str;

thread_local! {
    static CURRENT_NODE: Cell<Option<(Port, usize)>> = const { Cell::new(None) };
}

/// Output port and longest remaining chain including this node, independent of tracing.
pub fn current_analysis_node() -> Option<(&'static str, usize)> {
    CURRENT_NODE.get()
}

pub(super) struct Node<'a> {
    pub output: Port,
    pub inputs: &'static [Port],
    pub run: Box<dyn FnOnce() -> Result<()> + Send + 'a>,
}

impl Node<'_> {
    fn execute(self, steps: usize) -> Result<()> {
        struct Restore(Option<(Port, usize)>);
        impl Drop for Restore {
            fn drop(&mut self) {
                CURRENT_NODE.set(self.0);
            }
        }
        let _restore = Restore(CURRENT_NODE.replace(Some((self.output, steps))));
        trace::event("analysis_node", || {
            serde_json::json!({
                "output":self.output, "inputs":self.inputs, "remaining_steps":steps
            })
        });
        (self.run)()
    }
}

// Resolve all required producers before taking a single model lease. A supplied
// port (e.g. the bank on upgrade) terminates the walk and excludes its writer.
fn require(
    port: Port,
    nodes: &[Node<'_>],
    ready: &[Port],
    selected: &mut Vec<Port>,
    path: &mut Vec<Port>,
) -> Result<()> {
    if ready.contains(&port) || selected.contains(&port) {
        return Ok(());
    }
    ensure!(
        !path.contains(&port),
        "cyclic analysis dependency {path:?} -> {port}"
    );
    let node = nodes
        .iter()
        .find(|node| node.output == port)
        .with_context(|| format!("unbound analysis input {path:?} -> {port}"))?;
    path.push(port);
    for &input in node.inputs {
        require(input, nodes, ready, selected, path)?;
    }
    path.pop();
    selected.push(port);
    Ok(())
}

pub(super) fn execute(
    nodes: Vec<Node<'_>>,
    mut ready: Vec<Port>,
    targets: &[Port],
    parallel: bool,
) -> Result<()> {
    for (index, node) in nodes.iter().enumerate() {
        ensure!(
            !nodes[..index]
                .iter()
                .any(|other| other.output == node.output),
            "conflicting analysis writers: {}",
            node.output
        );
    }
    let mut selected = Vec::new();
    for &target in targets {
        require(target, &nodes, &ready, &mut selected, &mut Vec::new())?;
    }
    // `require` emits producers before consumers. Count only edges in this request.
    let mut remaining = BTreeMap::new();
    for &port in selected.iter().rev() {
        let steps = nodes
            .iter()
            .filter(|node| node.inputs.contains(&port))
            .filter_map(|node| remaining.get(node.output).copied())
            .max()
            .unwrap_or(0usize)
            + 1;
        remaining.insert(port, steps);
    }
    let mut nodes: Vec<_> = nodes
        .into_iter()
        .enumerate()
        .filter(|(_, node)| remaining.contains_key(node.output))
        .collect();
    nodes.sort_by_key(|(_, node)| Reverse(remaining[node.output]));
    let next = |nodes: &[(usize, Node<'_>)], ready: &[Port]| {
        nodes
            .iter()
            .position(|(_, node)| node.inputs.iter().all(|input| ready.contains(input)))
    };
    if !parallel {
        while !nodes.is_empty() {
            let index = next(&nodes, &ready).context("no ready analysis node")?;
            let (_, node) = nodes.remove(index);
            let output = node.output;
            node.execute(remaining[output])?;
            ready.push(output);
        }
        return Ok(());
    }

    let max_concurrent = if crate::session::pm_ai_cpu_enabled() {
        2
    } else {
        4
    };
    let catalog = ModelCatalogSnapshot::capture()?;
    let call = trace::capture();
    let stopped = AtomicBool::new(false);
    thread::scope(|scope| {
        let (send, completed) = mpsc::channel();
        let mut running = 0;
        let mut errors = Vec::new();
        let mut panics = Vec::new();
        loop {
            while running < max_concurrent {
                let Some(index) = next(&nodes, &ready) else {
                    break;
                };
                if stopped.load(Ordering::Acquire) {
                    break;
                }
                let (order, node) = nodes.remove(index);
                let output = node.output;
                let steps = remaining[output];
                let (send, catalog, stopped) = (send.clone(), &catalog, &stopped);
                if let Err(error) = thread::Builder::new().spawn_scoped(scope, move || {
                    // Always notify the coordinator, even if a model panics.
                    let result = catch_unwind(AssertUnwindSafe(|| {
                        let _catalog = catalog.enter();
                        let _trace = trace::enter(call);
                        node.execute(steps)
                    }));
                    if !matches!(result, Ok(Ok(()))) {
                        stopped.store(true, Ordering::Release);
                    }
                    let _ = send.send((order, output, result));
                }) {
                    stopped.store(true, Ordering::Release);
                    errors.push((order, error.into()));
                    break;
                }
                running += 1;
            }
            if running == 0 {
                break;
            }
            let (order, port, result) = completed.recv()?;
            running -= 1;
            match result {
                Ok(Ok(())) => ready.push(port),
                Ok(Err(error)) => errors.push((order, error)),
                Err(panic) => panics.push((order, panic)),
            }
        }
        // Drain every started node before choosing by severity, then declaration order.
        if let Some((_, panic)) = panics.into_iter().min_by_key(|(order, _)| *order) {
            resume_unwind(panic);
        }
        if let Some((_, error)) = errors.into_iter().min_by_key(|(order, _)| *order) {
            return Err(error);
        }
        ensure!(nodes.is_empty(), "no ready analysis node");
        Ok(())
    })
}
