pub struct Keys {
    pub pieces: [[u64; 64]; 12],
    pub castling: [u64; 16],
    pub ep_file: [u64; 8],
    pub side: u64,
}

const fn splitmix(state: u64) -> (u64, u64) {
    let s = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = s;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (s, z ^ (z >> 31))
}

const fn generate() -> Keys {
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    let mut keys = Keys { pieces: [[0; 64]; 12], castling: [0; 16], ep_file: [0; 8], side: 0 };
    let mut p = 0;
    while p < 12 {
        let mut sq = 0;
        while sq < 64 {
            let (ns, v) = splitmix(s);
            s = ns;
            keys.pieces[p][sq] = v;
            sq += 1;
        }
        p += 1;
    }
    let mut i = 0;
    while i < 16 {
        let (ns, v) = splitmix(s);
        s = ns;
        keys.castling[i] = v;
        i += 1;
    }
    let mut f = 0;
    while f < 8 {
        let (ns, v) = splitmix(s);
        s = ns;
        keys.ep_file[f] = v;
        f += 1;
    }
    keys.side = splitmix(s).1;
    keys
}

pub static KEYS: Keys = generate();
