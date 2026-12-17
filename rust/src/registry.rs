//! Atomic JSON-backed local voice model registry (zero C dependencies).

use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRecord {
    pub id: u64,
    pub name: String,
    pub engine: String,
    pub model_path: String,
    pub index_path: Option<String>,
    pub sample_rate: u32,
    pub version: String,
    pub recommended_pitch: i32,
    pub notes: String,
    pub created_at: f64,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct RegistryStore {
    next_id: u64,
    models: Vec<ModelRecord>,
}

pub struct ModelRegistry {
    path: PathBuf,
}

impl ModelRegistry {
    pub fn new(path: impl AsRef<Path>) -> Self {
        let p = path.as_ref().to_path_buf();
        if let Some(parent) = p.parent() {
            let _ = fs::create_dir_all(parent);
        }
        Self { path: p }
    }

    fn load(&self) -> RegistryStore {
        if let Ok(text) = fs::read_to_string(&self.path) {
            if let Ok(store) = serde_json::from_str::<RegistryStore>(&text) {
                return store;
            }
        }
        RegistryStore {
            next_id: 1,
            models: Vec::new(),
        }
    }

    fn save(&self, store: &RegistryStore) -> Result<(), String> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
        let tmp = self.path.with_extension("json.tmp");
        let data = serde_json::to_string_pretty(store).map_err(|e| e.to_string())?;
        fs::write(&tmp, data).map_err(|e| e.to_string())?;
        fs::rename(&tmp, &self.path).map_err(|e| e.to_string())?;
        Ok(())
    }

    pub fn list_models(&self) -> Vec<ModelRecord> {
        let mut models = self.load().models;
        models.sort_by(|a, b| b.created_at.partial_cmp(&a.created_at).unwrap_or(std::cmp::Ordering::Equal));
        models
    }

    pub fn add_model(&self, mut record: ModelRecord) -> Result<ModelRecord, String> {
        let mut store = self.load();
        if store.models.iter().any(|m| m.name == record.name) {
            return Err(format!("Model '{}' already exists.", record.name));
        }
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);
        record.id = store.next_id.max(1);
        store.next_id = record.id + 1;
        if record.created_at <= 0.0 {
            record.created_at = now;
        }
        store.models.push(record.clone());
        self.save(&store)?;
        Ok(record)
    }

    pub fn upsert_model(&self, record: ModelRecord) -> Result<ModelRecord, String> {
        let _ = self.delete_model(&record.name);
        self.add_model(record)
    }

    pub fn delete_model(&self, name: &str) -> bool {
        let mut store = self.load();
        let before = store.models.len();
        store.models.retain(|m| m.name != name);
        let removed = store.models.len() < before;
        if removed {
            let _ = self.save(&store);
        }
        removed
    }
}
