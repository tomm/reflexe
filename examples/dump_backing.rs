//! Write one memory backing of a freshly loaded session to a file.

use reflexe::target::BACKINGS;
use reflexe::{Config, Session};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let session = Session::new(&Config::from_file(&args[1]).unwrap()).unwrap();
    let backing = BACKINGS.into_iter().find(|b| b.name() == args[2]).unwrap();
    std::fs::write(&args[3], session.mem().backing(backing)).unwrap();
}
