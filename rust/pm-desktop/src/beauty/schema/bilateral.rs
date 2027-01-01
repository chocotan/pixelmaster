//! The editor works in effective left/right values. Existing recipes retain
//! their master and two channel fields until the user changes this control.
use super::Control;
use pm_engine::AdjustParams;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairRole {
    Single,
    SignedOffset,
    UnsignedOffset,
    Maximum,
    /// The individual scalar remains a public binding for legacy recipes.
    Member,
}

#[derive(Clone, Copy)]
pub(crate) struct BilateralPair {
    pub left: f32,
    pub right: f32,
}

impl BilateralPair {
    pub fn link_to_left(&mut self) {
        self.right = self.left;
    }

    pub fn sides(self) -> [f32; 2] {
        [self.left, self.right]
    }

    /// A zero master makes either side independently representable, including
    /// zero under a maximum and opposite extremes under signed addition.
    fn flat(self) -> [f32; 3] {
        if self.left == self.right {
            [self.left, 0.0, 0.0]
        } else {
            [0.0, self.left, self.right]
        }
    }
}

impl Control {
    fn flat_sides(&self) -> Option<[&'static Control; 2]> {
        if matches!(self.pair_role, PairRole::Single | PairRole::Member) {
            return None;
        }
        let [left, right] = self.children else {
            return None;
        };
        Some([left, right])
    }

    pub(crate) fn bilateral_pair(&self, p: &AdjustParams) -> Option<BilateralPair> {
        let [left, right] = if let Some(binding) = self.absolute {
            (binding.values)(p)
        } else {
            let sides = self.flat_sides()?;
            let master = (self.value)(p);
            sides.map(|side| {
                let value = (side.value)(p);
                match self.pair_role {
                    // Face slimming also accepts negative legacy edits, even
                    // though the UI only offers new values from 0 to 100.
                    PairRole::SignedOffset => (master + value).clamp(-100.0, 100.0),
                    PairRole::UnsignedOffset => (master + value).clamp(0.0, 100.0),
                    PairRole::Maximum => master.max(value).clamp(0.0, 100.0),
                    PairRole::Single | PairRole::Member => unreachable!(),
                }
            })
        };
        Some(BilateralPair { left, right })
    }

    pub(crate) fn write_pair(&self, p: &mut AdjustParams, pair: BilateralPair) {
        if let Some(binding) = self.absolute {
            (binding.write)(p, Some(pair.sides()));
        } else if let Some([left, right]) = self.flat_sides() {
            let [master, l, r] = pair.flat();
            *(self.field)(p) = master;
            *(left.field)(p) = l;
            *(right.field)(p) = r;
        }
    }

    pub(super) fn pair_modified(&self, p: &AdjustParams) -> Option<bool> {
        if let Some(binding) = self.absolute {
            return Some((binding.present)(p) || (self.value)(p) != self.default_value());
        }
        // A split pair is a single edit in section counters and the filter.
        if self.pair_role == PairRole::Member {
            return Some(false);
        }
        let sides = self.flat_sides()?;
        Some(
            (self.value)(p) != self.default_value()
                || sides.iter().any(|c| (c.value)(p) != c.default_value()),
        )
    }

    pub(super) fn reset_pair(&self, p: &mut AdjustParams) -> bool {
        if let Some(binding) = self.absolute {
            (binding.write)(p, None);
        } else if let Some(sides) = self.flat_sides() {
            *(self.field)(p) = self.default_value();
            for side in sides {
                *(side.field)(p) = side.default_value();
            }
        } else {
            return false;
        }
        true
    }
}
