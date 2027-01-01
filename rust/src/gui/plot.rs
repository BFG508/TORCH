//! Scenes of [`crate::figure`] painted in the window.

use crate::figure::{Anchor, Color, Position, Scene, Shape, VIRIDIS};
use eframe::egui::{self, Color32, FontId, Mesh, Pos2, Rect, Stroke, epaint::TextShape, pos2};
use std::sync::Arc;

/// Cell outlines are skipped on meshes too fine to show them.
const MAX_OUTLINED: usize = 20_000;

/// A scene with its cells as ready-to-draw triangles.
pub struct Plot {
    pub scene: Scene,
    pub rect: Rect,
    meshes: Vec<Arc<Mesh>>,
}

fn color([r, g, b]: Color) -> Color32 {
    Color32::from_rgb(r, g, b)
}

impl Plot {
    pub fn new(scene: Scene, rect: Rect) -> Self {
        let place = |[x, y]: Position| rect.min + egui::vec2(x as f32, y as f32);
        let meshes = scene
            .shapes
            .iter()
            .filter_map(|(_, shape)| match shape {
                Shape::Cells { corners, colors, .. } => Some((corners, colors)),
                _ => None,
            })
            .map(|(corners, colors)| {
                let mut mesh = Mesh::default();
                mesh.reserve_vertices(4 * corners.len());
                mesh.reserve_triangles(2 * corners.len());
                for (i, (q, k)) in (0u32..).zip(corners.iter().zip(colors)) {
                    q.iter().for_each(|p| mesh.colored_vertex(place(*p), color(VIRIDIS[*k as usize])));
                    mesh.add_triangle(4 * i, 4 * i + 1, 4 * i + 2);
                    mesh.add_triangle(4 * i, 4 * i + 2, 4 * i + 3);
                }
                Arc::new(mesh)
            })
            .collect();
        Self { scene, rect, meshes }
    }

    pub fn paint(&self, painter: &egui::Painter) {
        let place = |p: &Position| -> Pos2 { self.rect.min + egui::vec2(p[0] as f32, p[1] as f32) };
        let mut meshes = self.meshes.iter();
        for (clip, shape) in &self.scene.shapes {
            let painter = match clip {
                Some([x0, x1, y0, y1]) => {
                    painter.with_clip_rect(Rect::from_min_max(place(&[*x0, *y0]), place(&[*x1, *y1])))
                }
                None => painter.clone(),
            };
            match shape {
                Shape::Cells { corners, outline, .. } => {
                    if let Some(mesh) = meshes.next() {
                        painter.add(egui::Shape::Mesh(mesh.clone()));
                    }
                    if *outline && corners.len() <= MAX_OUTLINED {
                        // Neighbors draw the other two sides.
                        let stroke = Stroke::new(0.5, Color32::from_black_alpha(50));
                        for [a, b, _, d] in corners {
                            painter.line_segment([place(a), place(b)], stroke);
                            painter.line_segment([place(a), place(d)], stroke);
                        }
                    }
                }
                Shape::Line { points, color: c, width, dashed } => {
                    let points: Vec<Pos2> = points.iter().map(place).collect();
                    let stroke = Stroke::new(*width as f32, color(*c));
                    if *dashed {
                        painter.extend(egui::Shape::dashed_line(&points, stroke, 6.0, 4.0));
                    } else {
                        painter.add(egui::Shape::line(points, stroke));
                    }
                }
                Shape::Dots { points, color: c } => {
                    for p in points {
                        painter.circle_filled(place(p), 2.6, color(*c));
                    }
                }
                Shape::Text { at, text, anchor, vertical } => {
                    let ink = color([34, 34, 34]);
                    let galley = painter.layout_no_wrap(text.clone(), FontId::proportional(13.0), ink);
                    let size = galley.size();
                    let along = match anchor {
                        Anchor::Start => 0.0,
                        Anchor::Middle => 0.5,
                        Anchor::End => 1.0,
                    } * size.x;
                    let p = place(at);
                    let (corner, angle) = if *vertical {
                        (pos2(p.x - 0.5 * size.y, p.y + along), -std::f32::consts::FRAC_PI_2)
                    } else {
                        (pos2(p.x - along, p.y - 0.5 * size.y), 0.0)
                    };
                    let mut text = TextShape::new(corner, galley, ink);
                    text.angle = angle;
                    painter.add(text);
                }
            }
        }
    }
}
