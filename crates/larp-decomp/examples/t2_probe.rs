//! t2_probe <created-shaders.bin> <index>: lifts one container, prints its DIR, then T2's
//! rewrite log with the facts of each rewritten value's operands and its users. Debugging
//! aid; prints to stdout only.
use larp_decomp::lift::{LiftInput, lift};

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let bytes = std::fs::read(&a[1]).unwrap();
    let want: usize = a[2].parse().unwrap();
    let mut o = 8;
    let mut k = 0;
    let c = loop {
        let n = u32::from_le_bytes(bytes[o..o + 4].try_into().unwrap()) as usize;
        o += 4;
        if k == want {
            break &bytes[o..o + n];
        }
        o += n;
        k += 1;
    };
    larp_shader::emit::set_host_max_wave(32);
    let (native, p) = larp_shader::emit::decomp_input(c).unwrap();
    let st = larp_shader::structure::structure(&p).unwrap();
    let l = lift(&LiftInput { program: &p, structured: &st, native: Some(&native), io: None, resources: None }).unwrap();
    let mut f = l.function;
    println!("{f}");
    let dd = larp_decomp::dir_dag::build(&f);
    let rw = larp_decomp::idiom::rewrite_function(&mut f);
    let users = dd.dag.users();
    for (r, v) in &rw.log {
        let n = dd.map[v];
        let node = dd.dag.node(n);
        println!("== {} @ {} node {} {:?}", larp_decomp::idiom::rule(*r).name, v.0, n.0, node.op);
        for &x in &node.args {
            println!("   arg n{} {:?} {:?}", x.0, dd.dag.node(x).op, rw.facts.get(x));
        }
        for &u in &users[n.ix()] {
            println!("   user n{} {:?} args {:?}", u.0, dd.dag.node(u).op, dd.dag.node(u).args);
        }
        println!("   root {}", dd.dag.roots.contains(&n));
    }
    println!("{f}");
}
