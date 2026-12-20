//! Model size and the level `L0`-`L5` (the model-access rules). Cheap and read-only; the scores come from [`crate::eval`].

use nb_pow::neuralhash::Profile;

/// Parameters of a profile: all tensors, and one attempt's (trunk plus one expert).
pub fn params(profile: &Profile) -> (u64, u64) {
    let total = profile.tensors().iter().map(|t| t.len() as u64).sum();
    (total, profile.active_params() as u64)
}

/// `n` parameters in billions with two significant digits: `"0.21B"`, `"0.43B"`, `"13B"`.
pub fn billions(n: u64) -> String {
    let b = n as f64 / 1e9;
    if b >= 10.0 {
        format!("{b:.0}B")
    } else if b >= 1.0 {
        format!("{b:.1}B")
    } else if b >= 0.1 {
        format!("{b:.2}B")
    } else {
        format!("{b:.3}B")
    }
}

/// The display string of a model's size: `"0.21B"` with one lane, `"0.53B total / 0.43B active"` with more.
pub fn size_string(profile: &Profile) -> String {
    let (total, active) = params(profile);
    if total == active { billions(total) } else { format!("{} total / {} active", billions(total), billions(active)) }
}

/// One benchmark's result.
#[derive(Clone, Debug, PartialEq)]
pub struct Bench {
    pub name: String,
    /// Accuracy and chance level, both in [0, 1].
    pub accuracy: f64,
    pub chance: f64,
    /// Part of the level (false: reported only, e.g. a benchmark whose license audit excludes it).
    pub for_level: bool,
    pub items: usize,
}

/// The scores of one evaluation of the pinned suite.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Scores {
    /// Bits per byte on the held-out shards (`None` if the suite has none).
    pub bits_per_byte: Option<f64>,
    pub benchmarks: Vec<Bench>,
    /// Accuracy on the held-out NeuralBlock quiz.
    pub quiz: Option<f64>,
}

/// The thresholds of the levels that rest on reference models (the suite's manifest pins them).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Thresholds {
    /// Average benchmark accuracy of Pythia-160M and Pythia-410M on the same suite.
    pub pythia_160m: Option<f64>,
    pub pythia_410m: Option<f64>,
}

/// Points of accuracy by which a model counts as comparable to a reference model.
const COMPARABLE: f64 = 0.01;

impl Scores {
    /// The average accuracy and average chance of the benchmarks that count for the level.
    pub fn average(&self) -> Option<(f64, f64)> {
        let b: Vec<&Bench> = self.benchmarks.iter().filter(|b| b.for_level).collect();
        if b.is_empty() {
            return None;
        }
        let n = b.len() as f64;
        Some((b.iter().map(|x| x.accuracy).sum::<f64>() / n, b.iter().map(|x| x.chance).sum::<f64>() / n))
    }

    /// The level (0-5) and the reason, by the model-access rules: `L5` beyond Pythia-410M, `L4` comparable to it, `L3`
    /// comparable to Pythia-160M, `L2` average accuracy above chance by 10 points, `L1` bits per byte below 1.5,
    /// otherwise `L0`. A level that needs a threshold the suite does not pin is not given.
    pub fn level(&self, th: &Thresholds) -> (u8, String) {
        if let Some((acc, chance)) = self.average() {
            if let Some(p) = th.pythia_410m {
                if acc > p + COMPARABLE {
                    return (5, format!("average accuracy {:.1}% beyond Pythia-410M's {:.1}%", 100.0 * acc, 100.0 * p));
                }
                if acc >= p - COMPARABLE {
                    return (
                        4,
                        format!("average accuracy {:.1}% comparable to Pythia-410M's {:.1}%", 100.0 * acc, 100.0 * p),
                    );
                }
            }
            if let Some(p) = th.pythia_160m
                && acc >= p - COMPARABLE
            {
                return (
                    3,
                    format!("average accuracy {:.1}% comparable to Pythia-160M's {:.1}%", 100.0 * acc, 100.0 * p),
                );
            }
            if acc > chance + 0.10 {
                return (2, format!("average accuracy {:.1}%, chance {:.1}%", 100.0 * acc, 100.0 * chance));
            }
        }
        if let Some(bpb) = self.bits_per_byte
            && bpb < 1.5
        {
            return (1, format!("{bpb:.3} bits per byte"));
        }
        (0, "random: no score above its threshold".into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sizes_have_two_significant_digits() {
        assert_eq!(billions(206_913_536), "0.21B");
        assert_eq!(billions(433_645_568), "0.43B");
        assert_eq!(billions(13_300_000_000), "13B");
        assert_eq!(billions(1_234_000_000), "1.2B");
    }

    #[test]
    fn levels_follow_the_thresholds() {
        let bench = |acc: f64| Bench { name: "x".into(), accuracy: acc, chance: 0.25, for_level: true, items: 100 };
        let th = Thresholds { pythia_160m: Some(0.40), pythia_410m: Some(0.45) };
        let s = |bpb: Option<f64>, acc: Option<f64>| Scores {
            bits_per_byte: bpb,
            benchmarks: acc.map(bench).into_iter().collect(),
            quiz: None,
        };
        assert_eq!(s(Some(3.0), Some(0.25)).level(&th).0, 0);
        assert_eq!(s(Some(1.2), Some(0.26)).level(&th).0, 1);
        assert_eq!(s(Some(1.2), Some(0.36)).level(&th).0, 2);
        assert_eq!(s(Some(1.0), Some(0.40)).level(&th).0, 3);
        assert_eq!(s(Some(1.0), Some(0.45)).level(&th).0, 4);
        assert_eq!(s(Some(1.0), Some(0.50)).level(&th).0, 5);
        assert_eq!(s(Some(1.0), Some(0.50)).level(&Thresholds::default()).0, 2);
    }
}
