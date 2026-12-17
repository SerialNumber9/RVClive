#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

#[path = "../../../rust/src/audio_io.rs"]
mod audio_io;
#[path = "../../../rust/src/core.rs"]
mod core;
#[path = "../../../rust/src/engine.rs"]
mod engine;
#[path = "../../../rust/src/registry.rs"]
mod registry;
#[path = "../../../rust/src/security.rs"]
mod security;
#[path = "../../../rust/src/server.rs"]
mod server;
#[path = "../../../rust/src/training.rs"]
mod training;

use std::net::SocketAddr;
use std::path::PathBuf;
use tauri::Manager;

#[tauri::command]
fn win_cmd(window: tauri::Window, cmd: String) {
    match cmd.as_str() {
        "drag" => {
            let _ = window.start_dragging();
        }
        "minimize" => {
            let _ = window.minimize();
        }
        "maximize" => {
            if window.is_maximized().unwrap_or(false) {
                let _ = window.unmaximize();
            } else {
                let _ = window.maximize();
            }
        }
        "close" => {
            let _ = window.close();
        }
        _ => {}
    }
}

fn main() {
    let workspace = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."))
        .join("RVC-Workbench");

    let (tx, rx) = std::sync::mpsc::channel::<u16>();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Runtime::new().expect("Tokio runtime failed");
        rt.block_on(async move {
            let preferred: SocketAddr = ([127, 0, 0, 1], 8765).into();
            let listener = match tokio::net::TcpListener::bind(preferred).await {
                Ok(l) => l,
                Err(_) => tokio::net::TcpListener::bind(SocketAddr::from(([127, 0, 0, 1], 0)))
                    .await
                    .expect("Failed to bind local port"),
            };
            let port = listener.local_addr().map(|a| a.port()).unwrap_or(8765);
            let _ = tx.send(port);
            let app = server::build_router(workspace, Vec::new());
            let _ = axum::serve(listener, app).await;
        });
    });

    let port = rx.recv().unwrap_or(8765);
    let url: tauri::Url = format!("http://127.0.0.1:{port}").parse().unwrap();

    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![win_cmd])
        .setup(move |app| {
            if let Some(win) = app.get_webview_window("main") {
                let _ = win.navigate(url);
            }
            Ok(())
        })
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
