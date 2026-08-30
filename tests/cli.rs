#![allow(clippy::unwrap_used)]

use std::process::{Command, Output};

fn run(arguments: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_ultraiso-keygen"))
        .args(arguments)
        .output()
        .expect("CLI should start")
}

#[test]
fn rejects_an_invalid_key_concisely() {
    let output = run(&["validate", "Selene Ward", "0000-0000-0000-0001"]);
    let stdout = String::from_utf8(output.stdout).unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert_eq!(stdout, "Invalid registration.\n");
}

#[test]
fn rejects_flag_cancellation_without_a_table_hit() {
    let output = run(&["validate", "Regression Probe", "7290-54A9-64F2-9A86"]);
    let stdout = String::from_utf8(output.stdout).unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert_eq!(stdout, "Invalid registration.\n");
}
