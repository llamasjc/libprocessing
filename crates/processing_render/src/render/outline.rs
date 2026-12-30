//! Outlines of 3D shapes: every edge is a flat strip that faces the camera and is as wide as the
//! stroke weight in pixels at any distance, as in Processing's P3D.
use std::{
    collections::{BTreeMap, HashMap},
    sync::Mutex,
};

use bevy::{
    asset::RenderAssetUsages,
    math::Affine3A,
    mesh::{Indices, PrimitiveTopology, VertexAttributeValues},
    prelude::*,
};

use crate::render::{command::ShapeKind, primitive::ShapeBuilder};

pub type Edge = (Vec3, Vec3);

/// Edges in front of the camera by less than this are cut off, so they can't turn inside out.
const NEAREST: f32 = 1e-2;
/// How much nearer than its shape an outline is drawn, or the shape's own faces would hide it.
const PULL: f32 = 2e-3;

/// How the canvas looks at the scene.
#[derive(Clone, Copy)]
pub struct View {
    pub clip_from_view: Mat4,
    pub world_from_view: Affine3A,
    /// The canvas size in pixels.
    pub size: Vec2,
    /// The plain 2D view, where call order alone decides what is in front.
    pub flat: bool,
}

impl View {
    /// The point as pixels from the middle of the canvas, and its distance (1 if there is no
    /// perspective).
    fn pixel(&self, p: Vec3) -> (Vec2, f32) {
        let clip = self.clip_from_view * p.extend(1.0);
        (clip.xy() / clip.w * self.size / 2.0, clip.w)
    }

    /// Moves a point `pixels` across the canvas, and a little towards the camera.
    fn shift(&self, p: Vec3, distance: f32, pixels: Vec2) -> Vec3 {
        let m = &self.clip_from_view;
        let per_pixel = 2.0 * distance / self.size / Vec2::new(m.x_axis.x, m.y_axis.y);
        let p = p + (pixels * per_pixel).extend(0.0);
        if self.flat {
            p
        } else if m.w_axis.w == 0.0 {
            p * (1.0 - PULL)
        } else {
            // without perspective, "nearer" is a larger depth, whichever way along z that is
            p + Vec3::Z * (m.z_axis.z.signum() * 100.0 * PULL)
        }
    }

    /// The part of the edge that is in front of the camera.
    fn cut(&self, a: Vec3, b: Vec3) -> Option<Edge> {
        let distance = |p: Vec3| self.clip_from_view.row(3).dot(p.extend(1.0));
        let (da, db) = (distance(a), distance(b));
        match (da >= NEAREST, db >= NEAREST) {
            (true, true) => Some((a, b)),
            (true, false) => Some((a, a.lerp(b, (da - NEAREST) / (da - db)))),
            (false, true) => Some((b.lerp(a, (db - NEAREST) / (db - da)), b)),
            // also where a coordinate is NaN
            (false, false) => None,
        }
    }
}

/// The strips for `edges`, in view space.
pub fn outline_mesh(
    edges: &[Edge],
    world_from_local: Affine3A,
    view: &View,
    weight: f32,
    color: Color,
) -> Mesh {
    let view_from_local = view.world_from_view.inverse() * world_from_local;
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(edges.len() * 4);
    let mut indices: Vec<u32> = Vec::with_capacity(edges.len() * 6);
    for (a, b) in edges {
        let ends = view.cut(
            view_from_local.transform_point3(*a),
            view_from_local.transform_point3(*b),
        );
        let Some((a, b)) = ends else { continue };
        let ((pa, da), (pb, db)) = (view.pixel(a), view.pixel(b));
        // half the weight past each end, so that corners are closed and a point is a square
        let half = weight / 2.0;
        let length = pa.distance(pb);
        let along = (pb - pa).try_normalize().unwrap_or(Vec2::X) * half;
        let across = along.perp();
        let first = positions.len() as u32;
        // The ends go on along the edge itself, or the strip would sink into the shape. Where the
        // edge points at the camera that could be a long way, so there they go sideways.
        let corners = if length > half {
            let beyond = |from: Vec3, to: Vec3, d_from: f32, d_to: f32| {
                let part = half / length;
                let along_edge = part * d_from / (d_to + part * (d_to - d_from)).max(d_to / 2.0);
                let p = from - (to - from) * along_edge;
                (p, d_from - (d_to - d_from) * along_edge)
            };
            let ((a, da), (b, db)) = (beyond(a, b, da, db), beyond(b, a, db, da));
            [
                (a, da, -across),
                (a, da, across),
                (b, db, across),
                (b, db, -across),
            ]
        } else {
            [
                (a, da, -along - across),
                (a, da, -along + across),
                (b, db, along + across),
                (b, db, along - across),
            ]
        };
        positions.extend(corners.map(|(p, d, by)| view.shift(p, d.max(NEAREST), by).to_array()));
        indices.extend([0, 1, 2, 0, 2, 3].map(|i| first + i));
    }

    let count = positions.len();
    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );
    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_NORMAL, vec![[0.0, 0.0, 1.0]; count]);
    mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, vec![[0.0, 0.0]; count]);
    mesh.insert_attribute(
        Mesh::ATTRIBUTE_COLOR,
        vec![color.to_linear().to_f32_array(); count],
    );
    mesh.insert_indices(Indices::U32(indices));
    mesh
}

/// The edges of a solid, each once. Those inside a flat face (the diagonals of a box) are only
/// there because the mesh is made of triangles, and are left out unless `all` is set.
pub fn mesh_edges(mesh: &Mesh, all: bool) -> Vec<Edge> {
    let Some(VertexAttributeValues::Float32x3(positions)) =
        mesh.attribute(Mesh::ATTRIBUTE_POSITION)
    else {
        return Vec::new();
    };
    let Some(indices) = mesh.indices() else {
        return Vec::new();
    };
    // corners are repeated for each face, and a round shape's seam doesn't meet to the last bit
    let largest = positions
        .iter()
        .flatten()
        .fold(f32::MIN_POSITIVE, |m, v| m.max(v.abs()));
    let key = |i: usize| positions[i].map(|v| (v / largest * 1e4).round() as i32);

    let mut edges: Vec<(Edge, Vec3, bool, u32)> = Vec::new();
    let mut seen: HashMap<([i32; 3], [i32; 3]), usize> = HashMap::new();
    let indices: Vec<usize> = indices.iter().collect();
    for t in indices.as_chunks::<3>().0 {
        let [a, b, c] = t.map(|i| Vec3::from(positions[i]));
        let normal = (b - a).cross(c - a).normalize_or_zero();
        if normal == Vec3::ZERO {
            continue; // the poles of a sphere have triangles with no area
        }
        for (i, j) in [(t[0], t[1]), (t[1], t[2]), (t[2], t[0])] {
            let (ki, kj) = (key(i), key(j));
            if ki == kj {
                continue;
            }
            let at = *seen.entry((ki.min(kj), ki.max(kj))).or_insert_with(|| {
                let edge = (positions[i].into(), positions[j].into());
                edges.push((edge, normal, false, 0));
                edges.len() - 1
            });
            let (_, first, inside, uses) = &mut edges[at];
            *uses += 1;
            *inside |= *uses > 1 && first.dot(normal) > 0.9999;
        }
    }
    edges
        .into_iter()
        .filter(|(_, _, inside, _)| all || !inside)
        .map(|(edge, ..)| edge)
        .collect()
}

/// The edges of a sphere: those of all its triangles, as in Processing. Finding them takes longer
/// than drawing them, so they are kept, for a radius of 1.
pub fn sphere_edges(mesh: &Mesh, radius: f32, sectors: u32, stacks: u32) -> Vec<Edge> {
    static KEPT: Mutex<BTreeMap<(u32, u32), Vec<Edge>>> = Mutex::new(BTreeMap::new());
    if !radius.is_normal() {
        return Vec::new();
    }
    let mut kept = KEPT.lock().unwrap_or_else(|e| e.into_inner());
    if kept.len() > 32 {
        kept.clear(); // a sketch that changes the detail all the time
    }
    kept.entry((sectors, stacks))
        .or_insert_with(|| {
            let edges = mesh_edges(mesh, true).into_iter();
            edges.map(|(a, b)| (a / radius, b / radius)).collect()
        })
        .iter()
        .map(|&(a, b)| (a * radius, b * radius))
        .collect()
}

/// The edges Processing draws for a shape made of vertices with a z.
pub fn shape_edges(shape: &ShapeBuilder, close: bool) -> Vec<Edge> {
    let v: Vec<Vec3> = shape
        .full
        .iter()
        .map(|f| Vec3::new(f[0], f[1], f[2]))
        .collect();
    let n = v.len();
    let mut edges = Vec::new();
    let mut ring = |corners: &[usize]| {
        for (i, &a) in corners.iter().enumerate() {
            edges.push((v[a], v[corners[(i + 1) % corners.len()]]));
        }
    };
    match shape.kind {
        ShapeKind::Points => edges.extend(v.iter().map(|&p| (p, p))),
        ShapeKind::Lines => edges.extend(v.as_chunks::<2>().0.iter().map(|&[a, b]| (a, b))),
        ShapeKind::Triangles => (0..n / 3).for_each(|i| ring(&[3 * i, 3 * i + 1, 3 * i + 2])),
        ShapeKind::Quads => {
            (0..n / 4).for_each(|i| ring(&[4 * i, 4 * i + 1, 4 * i + 2, 4 * i + 3]))
        }
        ShapeKind::TriangleFan => (1..n.max(2) - 1).for_each(|i| ring(&[0, i, i + 1])),
        ShapeKind::TriangleStrip => (0..n.max(2) - 2).for_each(|i| ring(&[i, i + 1, i + 2])),
        ShapeKind::QuadStrip => {
            (0..n.max(2) / 2 - 1).for_each(|i| ring(&[2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2]))
        }
        ShapeKind::Polygon => {
            edges.extend(v.windows(2).map(|w| (w[0], w[1])));
            if close && n > 2 {
                edges.push((v[n - 1], v[0]));
            }
        }
    }
    edges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::primitive::{box_mesh, sphere_mesh};

    #[test]
    fn a_box_has_twelve_edges_and_no_diagonals() {
        let edges = mesh_edges(&box_mesh(10.0, 20.0, 30.0), false);
        assert_eq!(edges.len(), 12);
        assert!(edges.iter().all(|(a, b)| {
            let d = (*a - *b).abs();
            [Vec3::X * 10.0, Vec3::Y * 20.0, Vec3::Z * 30.0].contains(&d)
        }));
    }

    #[test]
    fn a_sphere_has_each_edge_once() {
        // 8 around, 4 down: 3 rings of 8, 4 rows of 8 upright, a diagonal in the 2 middle rows
        assert_eq!(
            sphere_edges(&sphere_mesh(5.0, 8, 4), 5.0, 8, 4).len(),
            24 + 32 + 16
        );
    }

    #[test]
    fn kept_edges_fit_a_sphere_of_another_size() {
        for radius in [5.0, 20.0] {
            let edges = sphere_edges(&sphere_mesh(radius, 8, 4), radius, 8, 4);
            assert_eq!(edges.len(), 72);
            assert!(
                edges
                    .iter()
                    .all(|(a, _)| (a.length() - radius).abs() < 1e-3)
            );
        }
    }

    #[test]
    fn a_shape_has_the_edges_processing_draws() {
        let count = |kind, n: usize, close| {
            let mut shape = ShapeBuilder::new(kind);
            for i in 0..n {
                shape.push_full(i as f32, 0.0, 1.0, 0.0, 0.0, false);
            }
            shape_edges(&shape, close).len()
        };
        assert_eq!(count(ShapeKind::Polygon, 4, true), 4);
        assert_eq!(count(ShapeKind::Polygon, 4, false), 3);
        assert_eq!(count(ShapeKind::Lines, 5, false), 2);
        assert_eq!(count(ShapeKind::Points, 5, false), 5);
        assert_eq!(count(ShapeKind::Triangles, 7, false), 6);
        assert_eq!(count(ShapeKind::Quads, 8, false), 8);
        assert_eq!(count(ShapeKind::QuadStrip, 6, false), 8);
        assert_eq!(count(ShapeKind::TriangleStrip, 4, false), 6);
        for kind in 0..8 {
            count(ShapeKind::from(kind), 0, true);
            count(ShapeKind::from(kind), 1, true);
        }
    }

    #[test]
    fn an_outline_is_as_wide_as_its_weight_at_any_distance() {
        let view = View {
            clip_from_view: Mat4::perspective_infinite_reverse_rh(1.0, 2.0, 1.0),
            world_from_view: Affine3A::from_translation(Vec3::Z * 50.0),
            size: Vec2::new(400.0, 200.0),
            flat: false,
        };
        let edge = (Vec3::new(-10.0, 0.0, 0.0), Vec3::new(10.0, 0.0, -300.0));
        let mesh = outline_mesh(&[edge], Affine3A::IDENTITY, &view, 6.0, Color::BLACK);
        let Some(VertexAttributeValues::Float32x3(p)) = mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            panic!()
        };
        for (i, j) in [(0, 1), (2, 3)] {
            let width = view
                .pixel(p[i].into())
                .0
                .distance(view.pixel(p[j].into()).0);
            assert!((width - 6.0).abs() < 0.05, "{width}");
        }
    }

    #[test]
    fn an_edge_behind_the_camera_is_left_out() {
        let view = View {
            clip_from_view: Mat4::perspective_infinite_reverse_rh(1.0, 1.0, 1.0),
            world_from_view: Affine3A::IDENTITY,
            size: Vec2::splat(100.0),
            flat: false,
        };
        let (front, behind) = (Vec3::Z * -5.0, Vec3::Z * 5.0);
        assert!(view.cut(behind, behind + Vec3::X).is_none());
        assert!(view.cut(Vec3::NAN, Vec3::NAN).is_none());
        let (a, b) = view.cut(front, behind).unwrap();
        assert!(a == front && b.z < 0.0);
    }
}
