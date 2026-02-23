use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct MatchFeatures {
    pub radiant_gold_advantage: f32,
    pub radiant_xp_advantage: f32,
    pub radiant_tower_diff: f32,
    pub radiant_kill_diff: f32,
    pub game_time_min: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct LinearModel {
    pub bias: f32,
    pub weights: Vec<f32>,
}

impl Default for LinearModel {
    fn default() -> Self {
        Self {
            bias: -0.2,
            weights: vec![0.00003, 0.00002, 0.6, 0.08, 0.04],
        }
    }
}

impl LinearModel {
    pub fn predict_radiant_win_prob(&self, features: &MatchFeatures) -> f32 {
        let x = [
            features.radiant_gold_advantage,
            features.radiant_xp_advantage,
            features.radiant_tower_diff,
            features.radiant_kill_diff,
            features.game_time_min,
        ];

        let z = self
            .weights
            .iter()
            .zip(x)
            .fold(self.bias, |acc, (w, xi)| acc + w * xi);
        sigmoid(z)
    }

    pub fn explain(&self, features: &MatchFeatures) -> Vec<(String, f32)> {
        let vals = [
            ("gold_advantage", features.radiant_gold_advantage),
            ("xp_advantage", features.radiant_xp_advantage),
            ("tower_diff", features.radiant_tower_diff),
            ("kill_diff", features.radiant_kill_diff),
            ("game_time_min", features.game_time_min),
        ];

        vals.into_iter()
            .zip(self.weights.iter())
            .map(|((name, val), w)| (name.to_string(), val * w))
            .collect()
    }
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn predicts_reasonable_probability() {
        let model = LinearModel::default();
        let features = MatchFeatures {
            radiant_gold_advantage: 7500.0,
            radiant_xp_advantage: 6000.0,
            radiant_tower_diff: 3.0,
            radiant_kill_diff: 12.0,
            game_time_min: 28.0,
        };

        let prob = model.predict_radiant_win_prob(&features);
        assert!(prob > 0.8, "expected > 0.8, got {prob}");
    }

    #[test]
    fn bearish_state_leads_to_lower_probability() {
        let model = LinearModel::default();
        let features = MatchFeatures {
            radiant_gold_advantage: -4000.0,
            radiant_xp_advantage: -3500.0,
            radiant_tower_diff: -2.0,
            radiant_kill_diff: -9.0,
            game_time_min: 22.0,
        };

        let prob = model.predict_radiant_win_prob(&features);
        assert!(prob < 0.3, "expected < 0.3, got {prob}");
    }
}
