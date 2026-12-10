use super::super::{
    Bytecode, ComputeHead, GraphicsHead, PIPELINE_IIDS, create_compute, create_graphics, pipeline,
    release,
};
use super::*;

const CONTAINER_COUNT: usize = 128;
const CONTAINER_SIZE: usize = 256 * 1024;

pub(super) struct TestDir(pub(super) std::path::PathBuf);

impl TestDir {
    pub(super) fn new() -> Self {
        // The clock alone is not enough: two tests that start on other
        // threads in the same tick got one folder and wrote the same files.
        // The count makes each name this process's own.
        static MADE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let seq = MADE.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../target")
            .join(format!(
                "shader-catalog-test-{}-{nonce}-{seq}",
                std::process::id()
            ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TestDir {
    fn drop(&mut self) {
        for file in [FILE, SHADERS_FILE, QUADS_FILE, DRAWN_FILE] {
            let _ = std::fs::remove_file(self.0.join(file));
        }
        let _ = std::fs::remove_dir(&self.0);
    }
}

/// Two tests here make a `TestDir` and run on threads of their own: each
/// has to get its own folder, also when both start in the same clock tick.
#[test]
fn test_dirs_made_at_once_on_many_threads_are_all_different() {
    const THREADS: usize = 16;
    for _ in 0..50 {
        let start = std::sync::Barrier::new(THREADS);
        let paths: Vec<std::path::PathBuf> = std::thread::scope(|s| {
            let made: Vec<_> = (0..THREADS)
                .map(|_| {
                    s.spawn(|| {
                        start.wait();
                        let dir = TestDir::new();
                        let path = dir.0.clone();
                        std::mem::forget(dir);
                        path
                    })
                })
                .collect();
            made.into_iter().map(|t| t.join().unwrap()).collect()
        });
        let mut unique = paths.clone();
        unique.sort();
        unique.dedup();
        for path in &unique {
            let _ = std::fs::remove_dir_all(path);
        }
        assert_eq!(unique.len(), paths.len(), "two test folders got one name");
    }
}

fn bytecode(container: &[u8]) -> Bytecode {
    Bytecode {
        code: container.as_ptr(),
        size: container.len(),
    }
}

fn register_compute(container: &[u8]) -> Arc<Shader> {
    let desc = ComputeHead {
        root: std::ptr::null(),
        stage: bytecode(container),
    };
    let mut out = std::ptr::null();
    assert_eq!(
        create_compute(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out),
        crate::object::S_OK
    );
    assert!(!out.is_null());
    let shader = Arc::clone(&pipeline(out).shaders[0]);
    assert_eq!(release(out), 0);
    assert!(
        shader.container.as_slice() == container,
        "registered bytes differ from input"
    );
    shader
}

fn register_graphics(vertex: &[u8], pixel: &[u8]) -> Vec<Arc<Shader>> {
    let desc = GraphicsHead {
        root: std::ptr::null(),
        stages: [vertex, pixel, &[], &[], &[]].map(bytecode),
    };
    let mut out = std::ptr::null();
    assert_eq!(
        create_graphics(std::ptr::null(), &desc, &PIPELINE_IIDS[0], &mut out),
        crate::object::S_OK
    );
    assert!(!out.is_null());
    let shaders = pipeline(out).shaders.clone();
    assert_eq!(release(out), 0);
    shaders
}

fn register_batch() -> Vec<Arc<Shader>> {
    let mut container = vec![0; CONTAINER_SIZE];
    (0..CONTAINER_COUNT)
        .map(|index| {
            container[..4].copy_from_slice(&(index as u32).to_le_bytes());
            register_compute(&container)
        })
        .collect()
}

#[test]
fn catalog_shares_registered_shader_payloads() {
    let dir = TestDir::new();
    super::super::blobs::use_pipeline_cache(dir.0.clone());
    let live = register_batch();
    let copied_bytes = {
        let queue = NOTED.lock().unwrap();
        let pending = &queue.as_ref().unwrap().fresh_shaders;
        assert_eq!(pending.len(), CONTAINER_COUNT);
        pending
            .iter()
            .zip(&live)
            .filter(|(queued, owner)| !Arc::ptr_eq(queued, owner))
            .map(|(queued, _)| queued.container.len())
            .sum::<usize>()
    };
    println!("pending shader payload: {copied_bytes} extra bytes for {CONTAINER_COUNT} containers");
    assert_eq!(
        copied_bytes, 0,
        "pending queue must share the registered shader payload"
    );

    let capacity = buffered_writer(std::io::sink()).capacity();
    assert!(capacity <= 1024 * 1024);
    assert_eq!(save().unwrap().unwrap(), (CONTAINER_COUNT, CONTAINER_COUNT));
    let shaders_path = dir.0.join(SHADERS_FILE);
    let recipes_path = dir.0.join(FILE);
    let mut disk = None;
    {
        let shaders = std::fs::read(&shaders_path).unwrap();
        let recipes = std::fs::read(&recipes_path).unwrap();
        let mut saved = 0;
        let whole = visit_shaders(&shaders, |hash, original| {
            let owner = &live[saved];
            assert_eq!(&hash.to_hex()[..16], owner.hash);
            assert!(
                original == owner.container.as_slice(),
                "stored container {saved} differs from input"
            );
            saved += 1;
        });
        assert_eq!(whole, shaders.len() as u64);
        assert_eq!(saved, CONTAINER_COUNT);
        let (listed, whole) = parse(&recipes);
        assert_eq!(whole, recipes.len() as u64);
        assert_eq!(listed.len(), CONTAINER_COUNT);
        for (recipe, owner) in listed.iter().zip(&live) {
            assert_eq!(
                recipe.shaders(),
                &[("compute", u64::from_str_radix(&owner.hash, 16).unwrap())]
            );
        }
        let payload = CONTAINER_COUNT * CONTAINER_SIZE;
        let metadata = shaders.len() - payload + recipes.len();
        println!(
            "cold catalog: {saved} containers and {} recipes, {payload} payload bytes, \
             {metadata} on-disk metadata bytes, {capacity} bytes of writer buffer",
            listed.len()
        );

        // Simulate the next process, whose noted keys and disk index are empty.
        *NOTED.lock().unwrap() = None;
        let _ = register_batch();
        let (added, total) = save_to(&dir.0, &mut disk, &NOTED, |_, _, _| {
            panic!("warm save opened the shader store for appending")
        })
        .unwrap()
        .unwrap();
        assert_eq!((added, total), (0, CONTAINER_COUNT));
        assert!(
            std::fs::read(&shaders_path).unwrap() == shaders,
            "warm save changed the shader store"
        );
        assert!(
            std::fs::read(&recipes_path).unwrap() == recipes,
            "warm save changed the recipe store"
        );
        println!("warm catalog: 0 new containers, {added} new recipes, both files byte-identical");
    }

    let barrier = std::sync::Barrier::new(2);
    let [first, second] = std::thread::scope(|scope| {
        let create = |pixel: &[u8]| {
            barrier.wait();
            register_graphics(b"shader catalog shared vertex", pixel)
        };
        let first = scope.spawn(move || create(b"shader catalog first pixel"));
        let second = scope.spawn(move || create(b"shader catalog second pixel"));
        [first.join().unwrap(), second.join().unwrap()]
    });
    assert!(Arc::ptr_eq(&first[0], &second[0]));
    assert_ne!(first[1].hash, second[1].hash);
    assert_eq!(
        save_to(&dir.0, &mut disk, &NOTED, append_shaders)
            .unwrap()
            .unwrap(),
        (2, CONTAINER_COUNT + 2)
    );
    let shaders = std::fs::read(shaders_path).unwrap();
    let mut counts = HashMap::new();
    let whole = visit_shaders(&shaders, |hash, _| {
        *counts.entry(hash.to_hex()[..16].to_owned()).or_insert(0) += 1
    });
    assert_eq!(whole, shaders.len() as u64);
    assert_eq!(counts.len(), CONTAINER_COUNT + 3);
    assert!(counts.values().all(|count| *count == 1));
    for shader in [&first[0], &first[1], &second[1]] {
        assert_eq!(counts.get(&shader.hash), Some(&1));
    }
    let recipes_bytes = std::fs::read(recipes_path).unwrap();
    let (listed, _) = parse(&recipes_bytes);
    for shaders in [&first, &second] {
        let stages: Vec<_> = shaders
            .iter()
            .map(|shader| (shader.stage, u64::from_str_radix(&shader.hash, 16).unwrap()))
            .collect();
        assert_eq!(
            listed
                .iter()
                .filter(|recipe| recipe.shaders() == stages.as_slice())
                .count(),
            1
        );
    }
    println!("concurrent registration: two recipes, one stored record for their shared container");
}

fn census_subobject(kind: u32, data: &[u8]) -> Vec<u8> {
    let mut out = kind.to_le_bytes().to_vec();
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    out
}

#[test]
fn census_lists_each_creation_with_its_key_and_quad_variant() {
    let dir = TestDir::new();
    let mut depth = vec![1u8, 0, 0, 0];
    depth.resize(52, 0);
    let state: Vec<u8> = [
        census_subobject(14, &3i32.to_le_bytes()),
        census_subobject(16, &20u32.to_le_bytes()),
        census_subobject(17, &[1, 0, 0, 0, 0, 0, 0, 0]),
        census_subobject(11, &depth),
    ]
    .concat();
    let mut graphics = vec![2u8, 0];
    graphics.extend_from_slice(&0x1111u64.to_le_bytes());
    graphics.push(1);
    graphics.extend_from_slice(&0x2222u64.to_le_bytes());
    graphics.push(1);
    graphics.extend_from_slice(&state);
    let mut compute = vec![1u8, 5];
    compute.extend_from_slice(&0x3333u64.to_le_bytes());
    compute.push(0);
    let mut file = TAG.to_vec();
    for body in [&graphics, &compute] {
        file.extend_from_slice(&(body.len() as u32).to_le_bytes());
        file.extend_from_slice(body);
    }
    std::fs::write(dir.0.join(FILE), &file).unwrap();
    let (listed, _) = parse(&file);
    let key = listed[0].key();
    std::fs::write(dir.0.join(QUADS_FILE), format!("{}\n", super::super::make::quad_key(&key))).unwrap();
    std::fs::write(dir.0.join(DRAWN_FILE), format!("{key}\n")).unwrap();

    let mut out = Vec::new();
    census(&dir.0, &mut out).unwrap();
    let text = String::from_utf8(out).unwrap();
    let lines: Vec<&str> = text.lines().collect();
    assert_eq!(lines.len(), 4, "{text}");
    let row: Vec<&str> = lines[1].split('\t').collect();
    assert_eq!(row[1], key);
    assert_eq!(row[2], "graphics");
    assert_eq!(row[3], "vertex:0000000000001111,pixel:0000000000002222");
    let quad = super::super::make::quad_key(&key);
    assert_eq!(&row[9..], [quad.as_str(), "true", "true", "false", "true"]);
    assert!(lines[2].contains("\tcompute\tcompute:0000000000003333\t-"));
    assert_eq!(
        lines[3],
        "# records=2 distinct_keys=2 quad_listed=1 quad_without_creation=0 drawn_listed=1 drawn_without_creation=0"
    );
}
