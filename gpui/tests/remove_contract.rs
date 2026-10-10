#[path = "../src/remove.rs"]
pub mod remove;
#[cfg(test)]
mod tests {
    use super::remove::*;
    fn spot() -> Spot {
        Spot {
            mode: Mode::Clone,
            points: vec![Point::new(0.25, 0.5)],
            radius: 0.05,
            feather: 0.0,
            source_offset: Some(Point::new(0.5, -0.25)),
            ..Default::default()
        }
    }
    #[test]
    fn relative_source_uses_independent_width_height() {
        let s = spot();
        assert_eq!(
            s.sample_coordinate(25.5, 25.5, [100, 50]).unwrap(),
            Point::new(75.5, 13.0)
        );
        assert_eq!(s.source(), Some(Point::new(0.75, 0.25)));
        assert_eq!(s.target_roi([100, 50], 2.0).unwrap(), [15, 15, 20, 20]);
    }
    #[test]
    fn screen_mapping_handles_pan_zoom_and_outside() {
        let v = ImageViewport {
            x: 120.0,
            y: 70.0,
            width: 800.0,
            height: 400.0,
        };
        assert_eq!(v.normalized(320.0, 270.0), Some(Point::new(0.25, 0.5)));
        assert!(v.normalized(119.0, 100.0).is_none());
        assert!(v.normalized(f32::NAN, 100.0).is_none());
    }
    #[test]
    fn persistence_order_delete_and_clear() {
        let mut tool = RemoveTool::default();
        tool.brush.mode = Mode::Clone;
        tool.begin(Point::new(0.8, 0.4), true).unwrap();
        tool.begin(Point::new(0.2, 0.4), false).unwrap();
        tool.extend(Point::new(0.3, 0.4), [1000, 500]);
        tool.finish().unwrap();
        assert_eq!(
            tool.document.spots[0].source_offset,
            Some(Point::new(0.6, 0.0))
        );
        tool.brush.mode = Mode::Heal;
        tool.begin(Point::new(0.4, 0.4), false).unwrap();
        tool.finish().unwrap();
        let json = serde_json::to_string(&tool.document).unwrap();
        let decoded = RemoveDocument::from_json(&json).unwrap();
        assert_eq!(decoded, tool.document);
        assert_eq!(decoded.spots[0].mode, Mode::Clone);
        assert_eq!(decoded.spots[1].mode, Mode::Heal);
        assert!(tool.delete_selected());
        assert_eq!(tool.document.spots.len(), 1);
        tool.clear();
        assert!(tool.document.spots.is_empty());
    }
    #[test]
    fn hostile_parameters_and_missing_model_are_errors() {
        let mut s = spot();
        s.points[0].x = f32::NAN;
        assert!(s.validate().is_err());
        assert!(RemoveDocument::from_json(r#"{"version":2}"#).is_err());
        let mut tool = RemoveTool::default();
        tool.brush.mode = Mode::Lama;
        assert!(tool.begin(Point::new(0.5, 0.5), false).is_err());
        tool.brush.mode = Mode::Heal;
        assert!(tool.begin(Point::new(0.5, 0.5), false).is_ok());
    }
    struct Renderer {
        replaced: bool,
        published: bool,
    }
    impl RemoveRenderer for Renderer {
        fn source_identity(&self) -> anyhow::Result<(u64, u64, [u32; 2])> {
            Ok((if self.replaced { 2 } else { 1 }, 1, [100, 50]))
        }
        fn evaluate_ordered(
            &mut self,
            _: (u64, u64),
            _: &RemoveDocument,
        ) -> anyhow::Result<Vec<RepairPatch>> {
            self.replaced = true;
            Ok(vec![])
        }
        fn publish(&mut self, _: (u64, u64), _: &[RepairPatch]) -> anyhow::Result<()> {
            self.published = true;
            Ok(())
        }
    }
    #[test]
    fn stale_source_never_publishes() {
        let mut r = Renderer {
            replaced: false,
            published: false,
        };
        assert!(apply_document(&mut r, &RemoveDocument::default()).is_err());
        assert!(!r.published);
    }
    #[test]
    fn source_refresh_excludes_previous_radius_and_dust_geometry_is_bounded() {
        let s=spot();let scores=vec![0.0;48];
        let first=ranked_source_offsets(&scores,&s,[100,50],None).unwrap()[0];
        let refreshed=ranked_source_offsets(&scores,&s,[100,50],Some(first)).unwrap();
        assert!(refreshed.iter().all(|d|((d.x-first.x)*100.0).hypot((d.y-first.y)*50.0)>5.0));
        let points:Vec<_>=(40..44).flat_map(|y|(60..64).map(move|x|DustCandidate{x,y,strength:0.06})).collect();
        let detected=dust_spots(600,400,&points).unwrap();assert_eq!(detected.len(),1);assert_eq!(detected[0].mode,Mode::Heal);
        assert!((detected[0].points[0].x*600.0-62.0).abs()<0.01);
        assert!(dust_spots(600,400,&[DustCandidate{x:600,y:0,strength:0.1}]).is_err());
    }
    #[test]
    fn dragging_target_preserves_source_displacement_and_interpolates_strokes() {
        let mut tool=RemoveTool::default();tool.document.spots.push(spot());
        assert!(tool.begin_target_drag(Point::new(0.25,0.5),[100,50]));
        tool.extend(Point::new(0.35,0.6),[100,50]);tool.finish().unwrap();
        assert_eq!(tool.document.spots[0].source_offset,spot().source_offset);
        assert_eq!(tool.document.spots[0].points[0],Point::new(0.35,0.6));
        tool.begin(Point::new(0.1,0.1),false).unwrap();tool.extend(Point::new(0.8,0.1),[1000,500]);
        assert!(tool.pending().unwrap().points.len()>100);
    }
}
