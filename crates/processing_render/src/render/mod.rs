pub mod command;
pub mod filter;
pub mod material;
pub mod mesh_builder;
mod outline;
pub mod primitive;
pub mod style;
pub mod transform;

use bevy::{
    camera::{
        primitives::Aabb,
        visibility::{NoFrustumCulling, RenderLayers},
    },
    ecs::system::SystemParam,
    math::{Affine2, Affine3A, Mat4, Vec3A, Vec4},
    pbr::gpu_instance_batch::GpuBatchedMesh3d,
    prelude::*,
    render::render_resource::BlendState,
};
use command::{CommandBuffer, DrawCommand, ShapeMode};
use material::{MaterialKey, ProcessingExtendedMaterial};
use primitive::{
    ShapeBuilder, TessellationMode, VertexType, arc_fill, arc_stroke, bezier, box_mesh,
    build_direct_fill, build_direct_stroke, build_polygon_fill, build_polygon_stroke, capsule_mesh,
    cone_mesh, conical_frustum_mesh, curve, cylinder_mesh, ellipse, empty_mesh, line, plane_mesh,
    quad, sphere_mesh, tetrahedron_mesh, torus_mesh, triangle,
};
use style::{Fill, StyleStack};
use transform::TransformStack;

use crate::{
    Flush,
    geometry::Geometry,
    gltf::GltfNodeTransform,
    graphics::{ProcessingProjection, SurfaceSize},
    image::Image,
    material::ProcessingMaterial,
    material::custom::CustomMaterial,
    particles::{Particles, ParticlesDraw},
    render::{material::UntypedMaterial, primitive::rect},
    text::font::TextContext,
};

pub(crate) const BATCH_INDEX_STEP: f32 = 0.001;

/// Sort bias of a background, below that of any shape.
const BACKGROUND_BIAS: f32 = -1.0e6;

#[derive(Component)]
#[relationship(relationship_target = TransientMeshes)]
pub struct BelongsToGraphics(pub Entity);

#[derive(Component, Default)]
#[relationship_target(relationship = BelongsToGraphics, linked_spawn)]
pub struct TransientMeshes(Vec<Entity>);

/// The whole transform of a mesh whose [`Transform`] can't hold it: a position, a turn and a scale
/// have no room for a shear, nor for a stretch of something already turned.
#[derive(Component)]
pub struct FullTransform(Affine3A);

/// Puts each [`FullTransform`] in place, after Bevy has worked out the others.
pub fn apply_full_transforms(mut meshes: Query<(&FullTransform, &mut GlobalTransform)>) {
    for (full, mut global) in &mut meshes {
        *global = GlobalTransform::from(full.0);
    }
}

/// `transform` moved by `z_offset`, plus the [`FullTransform`] if a `Transform` can't hold it.
fn place(mut transform: Affine3A, z_offset: f32) -> (Transform, Option<FullTransform>) {
    transform.translation.z += z_offset;
    let m = transform.matrix3;
    let square = |a: Vec3A, b: Vec3A| a.dot(b).abs() <= 1e-4 * a.length() * b.length();
    let flat = m.determinant() == 0.0;
    if !flat
        && square(m.x_axis, m.y_axis)
        && square(m.x_axis, m.z_axis)
        && square(m.y_axis, m.z_axis)
    {
        let (scale, rotation, translation) = transform.to_scale_rotation_translation();
        return (
            Transform {
                translation,
                rotation,
                scale,
            },
            None,
        );
    }
    let at = Transform::from_translation(transform.translation.into());
    (at, Some(FullTransform(transform)))
}

#[derive(SystemParam)]
pub struct RenderResources<'w, 's> {
    commands: Commands<'w, 's>,
    meshes: ResMut<'w, Assets<Mesh>>,
    materials: ResMut<'w, Assets<ProcessingExtendedMaterial>>,
    custom_materials: ResMut<'w, Assets<CustomMaterial>>,
    particles_materials: ResMut<'w, Assets<crate::particles::material::ParticlesMaterial>>,
    particle_buffers: Query<'w, 's, &'static crate::compute::Buffer>,
}

struct BatchState {
    current_mesh: Option<Mesh>,
    material_key: Option<MaterialKey>,
    transform: Affine3A,
    draw_index: u32,
    render_layers: RenderLayers,
    graphics_entity: Entity,
    clip_rect: Option<[f32; 4]>,
    /// Which way along z each later batch moves so that it ends up in front:
    /// -1 for libprocessing's own cameras, +1 for a camera that looks the
    /// other way (a mode's own perspective, say). Without it a shape drawn
    /// later in another batch hides behind one drawn earlier.
    z_dir: f32,
    view: outline::View,
}

impl BatchState {
    fn new(graphics_entity: Entity, render_layers: RenderLayers, view: outline::View) -> Self {
        Self {
            current_mesh: None,
            material_key: None,
            transform: Affine3A::IDENTITY,
            draw_index: 0,
            render_layers,
            graphics_entity,
            clip_rect: None,
            z_dir: -1.0,
            view,
        }
    }
}

#[derive(Debug, Component)]
pub struct RenderState {
    pub style: StyleStack,
    pub transform: TransformStack,
    pub shape_builder: Option<ShapeBuilder>,
}

impl RenderState {
    pub fn new() -> Self {
        Self {
            style: StyleStack::new(),
            transform: TransformStack::new(),
            shape_builder: None,
        }
    }

    pub fn reset(&mut self) {
        self.style = StyleStack::new();
        self.transform = TransformStack::new();
        self.shape_builder = None;
    }

    pub fn begin_frame(&mut self) {
        self.transform = TransformStack::new();
        self.style.clear_saved();
        self.shape_builder = None;
    }

    pub fn fill_is_transparent(&self) -> bool {
        self.style
            .fill
            .color()
            .map(|c| c.alpha() < 1.0)
            .unwrap_or(false)
    }

    pub fn stroke_is_transparent(&self) -> bool {
        self.style
            .stroke_color
            .map(|c| c.alpha() < 1.0)
            .unwrap_or(false)
    }
}

impl Default for RenderState {
    fn default() -> Self {
        Self::new()
    }
}

pub fn flush_draw_commands(
    mut res: RenderResources,
    mut graphics: Query<
        (
            Entity,
            &mut CommandBuffer,
            &mut RenderState,
            &RenderLayers,
            &Projection,
            &Transform,
            &SurfaceSize,
        ),
        With<Flush>,
    >,
    p_images: Query<&Image>,
    p_geometries: Query<(&Geometry, Option<&GltfNodeTransform>)>,
    p_material_handles: Query<&UntypedMaterial>,
    mut p_particles: Query<&mut Particles>,
    p_particle_buffers: Query<&crate::compute::Buffer>,
    builtin_attributes: Res<crate::geometry::attribute::BuiltinAttributes>,
    p_fonts: Query<&crate::text::font::Font>,
    text_cx: Res<TextContext>,
    p_raster_draws: Query<
        (Entity, &RenderLayers),
        Or<(
            With<crate::particles::point_render::ParticleRasterDraw>,
            With<ParticlesDraw>,
        )>,
    >,
) {
    for (
        graphics_entity,
        mut cmd_buffer,
        mut state,
        render_layers,
        projection,
        camera_transform,
        size,
    ) in graphics.iter_mut()
    {
        for (raster_entity, raster_layers) in p_raster_draws.iter() {
            if raster_layers.intersects(render_layers) {
                res.commands
                    .entity(raster_entity)
                    .insert(Visibility::Hidden);
            }
        }

        let clip_from_view = projection.get_clip_from_view();
        let view_from_world = camera_transform.to_matrix().inverse();
        let world_from_clip = (clip_from_view * view_from_world).inverse();
        let draw_commands = std::mem::take(&mut cmd_buffer.commands);
        let view = outline::View {
            clip_from_view,
            world_from_view: camera_transform.compute_affine(),
            size: Vec2::new(size.0 as f32, size.1 as f32),
            flat: matches!(projection, Projection::Custom(p)
                if p.get::<ProcessingProjection>().is_some_and(|p| !p.fixed)),
        };
        let mut batch = BatchState::new(graphics_entity, render_layers.clone(), view);
        // nearer is a larger depth here (reverse z): later batches go the way
        // that makes them nearer for this camera
        let depth_at = |z: f32| {
            let c = clip_from_view * view_from_world * Vec4::new(0.0, 0.0, z, 1.0);
            if c.w.abs() > f32::EPSILON { c.z / c.w } else { c.z }
        };
        if depth_at(BATCH_INDEX_STEP) > depth_at(-BATCH_INDEX_STEP) {
            batch.z_dir = 1.0;
        }

        // A background covers all that was drawn before it, so none of that is drawn. (Left in, it
        // would show: a background is always the farthest thing in the scene.)
        let covered = draw_commands
            .iter()
            .rposition(|cmd| match cmd {
                DrawCommand::BackgroundColor(_) => true,
                DrawCommand::BackgroundImage(entity) => p_images.contains(*entity),
                _ => false,
            })
            .unwrap_or(0);

        for (i, cmd) in draw_commands.into_iter().enumerate() {
            if i < covered && cmd.draws() {
                match cmd {
                    DrawCommand::EndShape { .. } => state.shape_builder = None,
                    DrawCommand::Text { .. } => state.style.text_glyph_colors = None,
                    _ => {}
                }
                continue;
            }
            match cmd {
                DrawCommand::Fill(color) => {
                    state.style.fill = Fill::Color(color);
                }
                DrawCommand::FillBuffer(buf_entity) => {
                    state.style.fill = Fill::Buffer(buf_entity);
                }
                DrawCommand::NoFill => {
                    state.style.fill = Fill::None;
                }
                DrawCommand::StrokeColor(color) => {
                    state.style.stroke_color = Some(color);
                }
                DrawCommand::NoStroke => {
                    state.style.stroke_color = None;
                }
                DrawCommand::StrokeWeight(weight) => {
                    state.style.stroke_weight = weight;
                }
                DrawCommand::StrokeCap(cap) => {
                    state.style.stroke_config.line_cap = cap;
                }
                DrawCommand::StrokeJoin(join) => {
                    state.style.stroke_config.line_join = join;
                }
                DrawCommand::Roughness(r) => {
                    let mut pbr = state.style.material_key.as_pbr();
                    pbr.roughness = (r * 255.0) as u8;
                    pbr.blend_state = None;
                    state.style.material_key = pbr.into();
                }
                DrawCommand::Metallic(m) => {
                    let mut pbr = state.style.material_key.as_pbr();
                    pbr.metallic = (m * 255.0) as u8;
                    pbr.blend_state = None;
                    state.style.material_key = pbr.into();
                }
                DrawCommand::Emissive(color) => {
                    let mut pbr = state.style.material_key.as_pbr();
                    pbr.emissive = color.to_srgba().to_u8_array();
                    pbr.blend_state = None;
                    state.style.material_key = pbr.into();
                }
                DrawCommand::Texture(entity) => {
                    if let Ok(img) = p_images.get(entity) {
                        let mut pbr = state.style.material_key.as_pbr();
                        pbr.base_color_texture = Some(img.handle.clone());
                        state.style.material_key = pbr.into();
                    }
                }
                DrawCommand::NoTexture => {
                    if let MaterialKey::Pbr { .. } = &state.style.material_key {
                        let mut pbr = state.style.material_key.as_pbr();
                        pbr.base_color_texture = None;
                        state.style.material_key = pbr.into();
                    }
                }
                DrawCommand::TextureTransform(transform) => {
                    let mut pbr = state.style.material_key.as_pbr();
                    pbr.uv_transform = transform;
                    state.style.material_key = pbr.into();
                }
                DrawCommand::Unlit => {
                    state.style.material_key = MaterialKey::Color {
                        transparent: state.fill_is_transparent(),
                        background_image: None,
                        uv_transform: Affine2::IDENTITY,
                        blend_state: None,
                    };
                }
                DrawCommand::RectMode(mode) => {
                    state.style.rect_mode = mode;
                }
                DrawCommand::EllipseMode(mode) => {
                    state.style.ellipse_mode = mode;
                }
                DrawCommand::Rect { x, y, w, h, radii } => {
                    let (x, y, w, h) = apply_shape_mode(state.style.rect_mode, x, y, w, h);
                    let stroke_config = state.style.stroke_config;
                    add_fill(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color| {
                            rect(
                                mesh,
                                x,
                                y,
                                w,
                                h,
                                radii,
                                color,
                                TessellationMode::Fill,
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );

                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            rect(
                                mesh,
                                x,
                                y,
                                w,
                                h,
                                radii,
                                color,
                                TessellationMode::Stroke(weight),
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );
                }
                DrawCommand::Ellipse { cx, cy, w, h } => {
                    // apply_shape_mode converts to top-left corner form, then we
                    // compute center from that
                    let (x, y, w, h) = apply_shape_mode(state.style.ellipse_mode, cx, cy, w, h);
                    let cx = x + w / 2.0;
                    let cy = y + h / 2.0;
                    let stroke_config = state.style.stroke_config;
                    add_fill(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color| {
                            ellipse(
                                mesh,
                                cx,
                                cy,
                                w,
                                h,
                                color,
                                TessellationMode::Fill,
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );

                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            ellipse(
                                mesh,
                                cx,
                                cy,
                                w,
                                h,
                                color,
                                TessellationMode::Stroke(weight),
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );
                }
                DrawCommand::Line { x1, y1, x2, y2 } => {
                    let stroke_config = state.style.stroke_config;
                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            line(mesh, x1, y1, x2, y2, color, weight, &stroke_config)
                        },
                        &p_material_handles,
                    );
                }
                DrawCommand::Triangle {
                    x1,
                    y1,
                    x2,
                    y2,
                    x3,
                    y3,
                } => {
                    let stroke_config = state.style.stroke_config;
                    add_fill(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color| {
                            triangle(
                                mesh,
                                x1,
                                y1,
                                x2,
                                y2,
                                x3,
                                y3,
                                color,
                                TessellationMode::Fill,
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );

                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            triangle(
                                mesh,
                                x1,
                                y1,
                                x2,
                                y2,
                                x3,
                                y3,
                                color,
                                TessellationMode::Stroke(weight),
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );
                }
                DrawCommand::Quad {
                    x1,
                    y1,
                    x2,
                    y2,
                    x3,
                    y3,
                    x4,
                    y4,
                } => {
                    let stroke_config = state.style.stroke_config;
                    add_fill(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color| {
                            quad(
                                mesh,
                                x1,
                                y1,
                                x2,
                                y2,
                                x3,
                                y3,
                                x4,
                                y4,
                                color,
                                TessellationMode::Fill,
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );

                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            quad(
                                mesh,
                                x1,
                                y1,
                                x2,
                                y2,
                                x3,
                                y3,
                                x4,
                                y4,
                                color,
                                TessellationMode::Stroke(weight),
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );
                }
                DrawCommand::Point { x, y } => {
                    if let Some(color) = state.style.stroke_color {
                        let d = state.style.stroke_weight;
                        let material_key = material_key_with_color(
                            &state.style.material_key,
                            color,
                            state.style.blend_state,
                        );

                        if needs_batch(&batch, &state, &material_key) {
                            start_batch(
                                &mut res,
                                &mut batch,
                                &state,
                                material_key,
                                &p_material_handles,
                            );
                        }

                        if let Some(ref mut mesh) = batch.current_mesh {
                            let stroke_config = state.style.stroke_config;
                            let (x, y) = primitive::with_snapping(state.transform.current(), || {
                                primitive::snap(x, y)
                            });
                            ellipse(
                                mesh,
                                x,
                                y,
                                d,
                                d,
                                color,
                                TessellationMode::Fill,
                                &stroke_config,
                            );
                        }
                    }
                }
                DrawCommand::Arc {
                    cx,
                    cy,
                    w,
                    h,
                    start,
                    stop,
                    mode,
                } => {
                    let (x, y, w, h) = apply_shape_mode(state.style.ellipse_mode, cx, cy, w, h);
                    let cx = x + w / 2.0;
                    let cy = y + h / 2.0;
                    let stroke_config = state.style.stroke_config;
                    add_fill(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color| {
                            arc_fill(mesh, cx, cy, w, h, start, stop, mode, color, &stroke_config)
                        },
                        &p_material_handles,
                    );

                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            arc_stroke(
                                mesh,
                                cx,
                                cy,
                                w,
                                h,
                                start,
                                stop,
                                mode,
                                color,
                                weight,
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );
                }
                DrawCommand::Bezier {
                    x1,
                    y1,
                    x2,
                    y2,
                    x3,
                    y3,
                    x4,
                    y4,
                } => {
                    let stroke_config = state.style.stroke_config;
                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            bezier(
                                mesh,
                                x1,
                                y1,
                                x2,
                                y2,
                                x3,
                                y3,
                                x4,
                                y4,
                                color,
                                weight,
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );
                }
                DrawCommand::Curve {
                    x1,
                    y1,
                    x2,
                    y2,
                    x3,
                    y3,
                    x4,
                    y4,
                } => {
                    let stroke_config = state.style.stroke_config;
                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            curve(
                                mesh,
                                x1,
                                y1,
                                x2,
                                y2,
                                x3,
                                y3,
                                x4,
                                y4,
                                color,
                                weight,
                                &stroke_config,
                            )
                        },
                        &p_material_handles,
                    );
                }
                DrawCommand::BeginShape { kind } => {
                    state.shape_builder = Some(ShapeBuilder::new(kind));
                }
                DrawCommand::ShapeVertexFull { x, y, z, u, v, has_uv } => {
                    if let Some(ref mut sb) = state.shape_builder {
                        sb.push_full(x, y, z, u, v, has_uv);
                    }
                }
                DrawCommand::ShapeVertex { x, y } => {
                    if let Some(ref mut sb) = state.shape_builder {
                        sb.push_vertex(VertexType::Normal(x, y));
                    }
                }
                DrawCommand::ShapeBezierVertex {
                    cx1,
                    cy1,
                    cx2,
                    cy2,
                    x,
                    y,
                } => {
                    if let Some(ref mut sb) = state.shape_builder {
                        sb.push_vertex(VertexType::CubicBezier {
                            cx1,
                            cy1,
                            cx2,
                            cy2,
                            x,
                            y,
                        });
                    }
                }
                DrawCommand::ShapeQuadraticVertex { cx, cy, x, y } => {
                    if let Some(ref mut sb) = state.shape_builder {
                        sb.push_vertex(VertexType::QuadraticBezier { cx, cy, x, y });
                    }
                }
                DrawCommand::ShapeCurveVertex { x, y } => {
                    if let Some(ref mut sb) = state.shape_builder {
                        sb.push_vertex(VertexType::CurveVertex(x, y));
                    }
                }
                DrawCommand::BeginContour => {
                    if let Some(ref mut sb) = state.shape_builder {
                        sb.begin_contour();
                    }
                }
                DrawCommand::EndContour => {
                    if let Some(ref mut sb) = state.shape_builder {
                        sb.end_contour();
                    }
                }
                DrawCommand::EndShape { close }
                    if state
                        .shape_builder
                        .as_ref()
                        .is_some_and(|sb| sb.full.iter().any(|f| f[2] != 0.0 || f[5] != 0.0)) =>
                {
                    // Fork: 3D or textured shape, built from its full vertices.
                    if let Some(sb) = state.shape_builder.take() {
                        add_fill(
                            &mut res,
                            &mut batch,
                            &state,
                            |mesh, color| {
                                crate::render::primitive::shape::build_full_fill(mesh, &sb, color)
                            },
                            &p_material_handles,
                        );
                        add_outline(
                            &mut res,
                            &mut batch,
                            &state,
                            || outline::shape_edges(&sb, close),
                            &p_material_handles,
                        );
                    }
                }
                DrawCommand::EndShape { close } => {
                    if let Some(sb) = state.shape_builder.take() {
                        let stroke_config = state.style.stroke_config;
                        use crate::render::command::ShapeKind;

                        match sb.kind {
                            ShapeKind::Polygon => {
                                add_fill(
                                    &mut res,
                                    &mut batch,
                                    &state,
                                    |mesh, color| {
                                        build_polygon_fill(mesh, &sb, close, color, &stroke_config)
                                    },
                                    &p_material_handles,
                                );
                                add_stroke(
                                    &mut res,
                                    &mut batch,
                                    &state,
                                    |mesh, color, weight| {
                                        build_polygon_stroke(
                                            mesh,
                                            &sb,
                                            close,
                                            color,
                                            weight,
                                            &stroke_config,
                                        )
                                    },
                                    &p_material_handles,
                                );
                            }
                            ShapeKind::Points => {
                                if let Some(color) = state.style.stroke_color {
                                    let d = state.style.stroke_weight;
                                    let material_key = material_key_with_color(
                                        &state.style.material_key,
                                        color,
                                        state.style.blend_state,
                                    );
                                    if needs_batch(&batch, &state, &material_key) {
                                        start_batch(
                                            &mut res,
                                            &mut batch,
                                            &state,
                                            material_key,
                                            &p_material_handles,
                                        );
                                    }
                                    if let Some(ref mut mesh) = batch.current_mesh {
                                        for v in &sb.contours[0].vertices {
                                            if let VertexType::Normal(x, y) = v {
                                                ellipse(
                                                    mesh,
                                                    *x,
                                                    *y,
                                                    d,
                                                    d,
                                                    color,
                                                    TessellationMode::Fill,
                                                    &stroke_config,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            ShapeKind::Lines => {
                                add_stroke(
                                    &mut res,
                                    &mut batch,
                                    &state,
                                    |mesh, color, weight| {
                                        build_direct_stroke(
                                            mesh,
                                            &sb,
                                            color,
                                            weight,
                                            &stroke_config,
                                        )
                                    },
                                    &p_material_handles,
                                );
                            }
                            _ => {
                                // Triangles, TriangleFan, TriangleStrip, Quads, QuadStrip
                                add_fill(
                                    &mut res,
                                    &mut batch,
                                    &state,
                                    |mesh, color| build_direct_fill(mesh, &sb, color),
                                    &p_material_handles,
                                );
                                add_stroke(
                                    &mut res,
                                    &mut batch,
                                    &state,
                                    |mesh, color, weight| {
                                        build_direct_stroke(
                                            mesh,
                                            &sb,
                                            color,
                                            weight,
                                            &stroke_config,
                                        )
                                    },
                                    &p_material_handles,
                                );
                            }
                        }
                    }
                }
                DrawCommand::Tint(color) => {
                    state.style.tint_color = Some(color);
                }
                DrawCommand::NoTint => {
                    state.style.tint_color = None;
                }
                DrawCommand::ImageMode(mode) => {
                    state.style.image_mode = mode;
                }
                DrawCommand::Image {
                    entity,
                    dx,
                    dy,
                    d_width,
                    d_height,
                    sx,
                    sy,
                    s_width,
                    s_height,
                } => {
                    let Some(p_image) = p_images.get(entity).ok() else {
                        warn!("Could not find PImage for entity {:?}", entity);
                        continue;
                    };

                    let img_w = p_image.size.width as f32;
                    let img_h = p_image.size.height as f32;
                    let dw = d_width.unwrap_or(img_w);
                    let dh = d_height.unwrap_or(img_h);
                    let (x, y, w, h) = apply_shape_mode(state.style.image_mode, dx, dy, dw, dh);

                    let uv_xform = match (sx, sy, s_width, s_height) {
                        (Some(sx), Some(sy), Some(sw), Some(sh)) => {
                            Affine2::from_scale_angle_translation(
                                Vec2::new(sw / img_w, sh / img_h),
                                0.0,
                                Vec2::new(sx / img_w, sy / img_h),
                            )
                        }
                        _ => Affine2::IDENTITY,
                    };

                    let tint = state.style.tint_color.unwrap_or(Color::WHITE);
                    let material_key = MaterialKey::Color {
                        transparent: tint.alpha() < 1.0,
                        background_image: Some(p_image.handle.clone()),
                        uv_transform: uv_xform,
                        blend_state: state.style.blend_state,
                    };
                    let stroke_config = state.style.stroke_config;

                    flush_batch(&mut res, &mut batch, &p_material_handles);
                    start_batch(
                        &mut res,
                        &mut batch,
                        &state,
                        material_key,
                        &p_material_handles,
                    );

                    if let Some(ref mut mesh) = batch.current_mesh {
                        rect(
                            mesh,
                            x,
                            y,
                            w,
                            h,
                            [0.0; 4],
                            tint,
                            TessellationMode::Fill,
                            &stroke_config,
                        );
                    }

                    flush_batch(&mut res, &mut batch, &p_material_handles);
                }
                DrawCommand::BackgroundColor(color) => {
                    flush_batch(&mut res, &mut batch, &p_material_handles);

                    let mesh = create_ndc_background_quad(world_from_clip, color, false);
                    let mesh_handle = res.meshes.add(mesh);

                    let material_key = MaterialKey::Color {
                        transparent: color.alpha() < 1.0,
                        background_image: None,
                        uv_transform: Affine2::IDENTITY,
                        // CppMode: an opaque background goes in the opaque pass. With a blend
                        // state it lands in the transparent pass, sorts last (it is nearest)
                        // and REPLACE wipes every transparent mesh drawn that frame.
                        blend_state: if color.alpha() < 1.0 {
                            Some(BlendState::REPLACE)
                        } else {
                            None
                        },
                    };
                    // a see-through one is sorted with the other see-through shapes: before them all
                    let material_handle =
                        material_key.to_material_biased(&mut res.materials, BACKGROUND_BIAS);

                    res.commands.spawn((
                        Mesh3d(mesh_handle),
                        UntypedMaterial(material_handle),
                        BelongsToGraphics(batch.graphics_entity),
                        Transform::IDENTITY,
                        batch.render_layers.clone(),
                    ));

                    batch.draw_index += 1;
                }
                DrawCommand::BackgroundImage(entity) => {
                    let Some(p_image) = p_images.get(entity).ok() else {
                        warn!("Could not find PImage for entity {:?}", entity);
                        continue;
                    };

                    flush_batch(&mut res, &mut batch, &p_material_handles);

                    let mesh = create_ndc_background_quad(world_from_clip, Color::WHITE, true);
                    let mesh_handle = res.meshes.add(mesh);

                    let material_key = MaterialKey::Color {
                        transparent: false,
                        background_image: Some(p_image.handle.clone()),
                        uv_transform: Affine2::IDENTITY,
                        blend_state: Some(BlendState::REPLACE),
                    };
                    let material_handle =
                        material_key.to_material_biased(&mut res.materials, BACKGROUND_BIAS);

                    res.commands.spawn((
                        Mesh3d(mesh_handle),
                        UntypedMaterial(material_handle),
                        BelongsToGraphics(batch.graphics_entity),
                        Transform::IDENTITY,
                        batch.render_layers.clone(),
                    ));

                    batch.draw_index += 1;
                }
                DrawCommand::PushMatrix => state.transform.push(),
                DrawCommand::PopMatrix => state.transform.pop(),
                DrawCommand::ResetMatrix => state.transform.reset(),
                DrawCommand::ApplyMatrix(m) => state.transform.apply(m),
                DrawCommand::PushStyle => state.style.push(),
                DrawCommand::PopStyle => state.style.pop(),
                DrawCommand::Translate(v) => state.transform.apply(Affine3A::from_translation(v)),
                DrawCommand::Rotate { angle, axis } => state
                    .transform
                    .apply(Affine3A::from_axis_angle(axis.normalize(), angle)),
                DrawCommand::Scale(v) => state.transform.apply(Affine3A::from_scale(v)),
                DrawCommand::ShearX { angle } => state.transform.apply(transform::shear_x(angle)),
                DrawCommand::ShearY { angle } => state.transform.apply(transform::shear_y(angle)),
                DrawCommand::Geometry(entity) => {
                    let Some((geometry, node_transform)) = p_geometries.get(entity).ok() else {
                        warn!("Could not find Geometry for entity {:?}", entity);
                        continue;
                    };

                    let material_key = material_key_with_fill(&state);
                    let material_handle = match &material_key {
                        MaterialKey::Custom {
                            entity: mat_entity,
                            blend_state,
                        } => {
                            let Some(untyped) = p_material_handles.get(*mat_entity).ok() else {
                                warn!("Could not find material for entity {:?}", mat_entity);
                                continue;
                            };
                            clone_custom_material_with_blend(
                                &mut res.custom_materials,
                                &untyped.0,
                                *blend_state,
                            )
                        }
                        // cppmode-geomfill: box()/sphere() meshes have no vertex colors, so the
                        // fill has to live in the material or they draw white
                        MaterialKey::Color { transparent, .. } => {
                            let fill_color = state.style.fill.color().unwrap_or(Color::WHITE);
                            let base = StandardMaterial {
                                base_color: fill_color,
                                unlit: true,
                                cull_mode: None,
                                alpha_mode: if state.style.blend_state.is_some() || *transparent {
                                    AlphaMode::Blend
                                } else {
                                    AlphaMode::Opaque
                                },
                                ..default()
                            };
                            res.materials
                                .add(ProcessingExtendedMaterial {
                                    base,
                                    extension: ProcessingMaterial {
                                        blend_state: state.style.blend_state,
                                        depth_write: None,
                                        depth_test: None,
                                        clip_rect: crate::render::material::clip_vec(state.style.clip_rect),
                                    },
                                })
                                .untyped()
                        }
                        _ => material_key.to_material(&mut res.materials),
                    };

                    flush_batch(&mut res, &mut batch, &p_material_handles);

                    let z_offset = batch.z_dir * (batch.draw_index as f32 * BATCH_INDEX_STEP);
                    let mut transform = state.transform.current();

                    // if the "source" geometry was parented in a gltf scene, we need to make sure that
                    // we apply the parent transform here to ensure the correct final transform
                    // TODO: think about how hierarchies should work, especially for retained
                    if let Some(nt) = node_transform {
                        transform *= nt.0.compute_affine();
                    }
                    let (transform, full) = place(transform, z_offset);

                    let mut entity = res.commands.spawn((
                        Mesh3d(geometry.handle.clone()),
                        UntypedMaterial(material_handle),
                        BelongsToGraphics(batch.graphics_entity),
                        transform,
                        batch.render_layers.clone(),
                    ));
                    if let Some(full) = full {
                        entity.insert(full);
                    }

                    batch.draw_index += 1;
                }
                DrawCommand::Particles {
                    particles,
                    geometry: None,
                    topology,
                } => {
                    let Ok(mut particles_data) = p_particles.get_mut(particles) else {
                        warn!("Could not find Particles for entity {:?}", particles);
                        continue;
                    };

                    let position_attr = builtin_attributes.position;
                    let Some(&buffer_entity) = particles_data.buffers.get(&position_attr) else {
                        warn!(
                            "particles(p) with no geometry needs a materialized `position` buffer"
                        );
                        continue;
                    };
                    let Ok(buffer) = p_particle_buffers.get(buffer_entity) else {
                        warn!("position buffer {:?} has no compute::Buffer", buffer_entity);
                        continue;
                    };
                    let position = buffer.handle.clone();
                    let count = particles_data.capacity;

                    let (index, indirect) = match particles_data.connectivity {
                        Some(connectivity) => {
                            let (Ok(index_buf), Ok(indirect_buf)) = (
                                p_particle_buffers.get(connectivity.index_buffer),
                                p_particle_buffers.get(connectivity.indirect_buffer),
                            ) else {
                                warn!("connectivity buffers for {:?} not found", particles);
                                continue;
                            };
                            (
                                Some(index_buf.handle.clone()),
                                Some(indirect_buf.handle.clone()),
                            )
                        }
                        None => (None, None),
                    };

                    let color = particles_data
                        .buffers
                        .get(&builtin_attributes.color)
                        .and_then(|&e| p_particle_buffers.get(e).ok())
                        .map(|b| b.handle.clone());
                    let normal = particles_data
                        .buffers
                        .get(&builtin_attributes.normal)
                        .and_then(|&e| p_particle_buffers.get(e).ok())
                        .map(|b| b.handle.clone());
                    let render_layers = batch.render_layers.clone();

                    flush_batch(&mut res, &mut batch, &p_material_handles);

                    let raster_draw = crate::particles::point_render::ParticleRasterDraw {
                        position,
                        count,
                        topology,
                        index,
                        indirect,
                        color,
                        normal,
                        blend: state.style.blend_state,
                    };
                    match particles_data.raster_draw_entity {
                        Some(e) => {
                            res.commands.entity(e).insert((
                                raster_draw,
                                render_layers,
                                Visibility::Visible,
                            ));
                        }
                        None => {
                            let e = res
                                .commands
                                .spawn((
                                    raster_draw,
                                    Visibility::Visible,
                                    Transform::default(),
                                    NoFrustumCulling,
                                    render_layers,
                                ))
                                .id();
                            particles_data.raster_draw_entity = Some(e);
                        }
                    }

                    batch.draw_index += 1;
                }
                DrawCommand::Particles {
                    particles,
                    geometry: Some(geometry),
                    topology: _,
                } => {
                    let Some((geometry_data, _)) = p_geometries.get(geometry).ok() else {
                        warn!("Could not find Geometry for entity {:?}", geometry);
                        continue;
                    };
                    let Ok(mut particles_data) = p_particles.get_mut(particles) else {
                        warn!("Could not find Particles for entity {:?}", particles);
                        continue;
                    };

                    let material_handle = if let Fill::Buffer(buf_entity) = state.style.fill {
                        match particles_fill_material(&mut res, buf_entity) {
                            Some(h) => h,
                            None => {
                                warn!("fill(buffer) entity {:?} not found", buf_entity);
                                continue;
                            }
                        }
                    } else {
                        let material_key = material_key_with_fill(&state);
                        match &material_key {
                            MaterialKey::Custom {
                                entity: mat_entity,
                                blend_state,
                            } => {
                                let Some(untyped) = p_material_handles.get(*mat_entity).ok() else {
                                    warn!("Could not find material for entity {:?}", mat_entity);
                                    continue;
                                };
                                clone_custom_material_with_blend(
                                    &mut res.custom_materials,
                                    &untyped.0,
                                    *blend_state,
                                )
                            }
                            _ => material_key.to_material(&mut res.materials),
                        }
                    };

                    flush_batch(&mut res, &mut batch, &p_material_handles);

                    let mesh_handle = geometry_data.handle.clone();
                    let capacity = particles_data.capacity;
                    let render_layers = batch.render_layers.clone();
                    match particles_data.draw_entity {
                        Some(e) => {
                            res.commands.entity(e).insert((
                                GpuBatchedMesh3d {
                                    mesh: mesh_handle,
                                    max_capacity: capacity,
                                },
                                UntypedMaterial(material_handle),
                                render_layers,
                                Visibility::Visible,
                            ));
                        }
                        None => {
                            let e = res
                                .commands
                                .spawn((
                                    GpuBatchedMesh3d {
                                        mesh: mesh_handle,
                                        max_capacity: capacity,
                                    },
                                    UntypedMaterial(material_handle),
                                    Aabb {
                                        center: Vec3A::ZERO,
                                        half_extents: Vec3A::splat(1000.0),
                                    },
                                    ParticlesDraw { particles },
                                    render_layers,
                                    Visibility::Visible,
                                ))
                                .id();
                            particles_data.draw_entity = Some(e);
                        }
                    }

                    batch.draw_index += 1;
                }
                DrawCommand::BlendMode(blend_state) => {
                    state.style.blend_state = blend_state;
                }
                DrawCommand::Clip(rect) => {
                    state.style.clip_rect = rect;
                }
                DrawCommand::ResetMaterial => {
                    state.style.material_key = style::Style::default().material_key;
                }
                DrawCommand::DepthTest(on) => {
                    // what was drawn before keeps the setting it was drawn with
                    flush_batch(&mut res, &mut batch, &p_material_handles);
                    material::set_depth_test(on);
                }
                DrawCommand::Material(entity) => {
                    state.style.material_key = MaterialKey::Custom {
                        entity,
                        blend_state: None,
                    };
                }
                DrawCommand::Box {
                    width,
                    height,
                    depth,
                } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        box_mesh(width, height, depth),
                        |mesh| outline::mesh_edges(mesh, false),
                        &p_material_handles,
                    );
                }
                DrawCommand::Sphere {
                    radius,
                    sectors,
                    stacks,
                } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        sphere_mesh(radius, sectors, stacks),
                        |mesh| outline::sphere_edges(mesh, radius, sectors, stacks),
                        &p_material_handles,
                    );
                }
                DrawCommand::Cylinder {
                    radius,
                    height,
                    detail,
                } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        cylinder_mesh(radius, height, detail),
                        |mesh| outline::mesh_edges(mesh, false),
                        &p_material_handles,
                    );
                }
                DrawCommand::Cone {
                    radius,
                    height,
                    detail,
                } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        cone_mesh(radius, height, detail),
                        |mesh| outline::mesh_edges(mesh, false),
                        &p_material_handles,
                    );
                }
                DrawCommand::Torus {
                    radius,
                    tube_radius,
                    major_segments,
                    minor_segments,
                } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        torus_mesh(radius, tube_radius, major_segments, minor_segments),
                        |mesh| outline::mesh_edges(mesh, false),
                        &p_material_handles,
                    );
                }
                DrawCommand::Plane { width, height } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        plane_mesh(width, height),
                        |mesh| outline::mesh_edges(mesh, false),
                        &p_material_handles,
                    );
                }
                DrawCommand::Capsule {
                    radius,
                    length,
                    detail,
                } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        capsule_mesh(radius, length, detail),
                        |mesh| outline::mesh_edges(mesh, false),
                        &p_material_handles,
                    );
                }
                DrawCommand::ConicalFrustum {
                    radius_top,
                    radius_bottom,
                    height,
                    detail,
                } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        conical_frustum_mesh(radius_top, radius_bottom, height, detail),
                        |mesh| outline::mesh_edges(mesh, false),
                        &p_material_handles,
                    );
                }
                DrawCommand::Tetrahedron { radius } => {
                    add_shape3d(
                        &mut res,
                        &mut batch,
                        &state,
                        tetrahedron_mesh(radius),
                        |mesh| outline::mesh_edges(mesh, false),
                        &p_material_handles,
                    );
                }
                DrawCommand::TextFont(font_entity) => {
                    if let Some(entity) = font_entity {
                        if let Ok(font) = p_fonts.get(entity) {
                            state.style.text_font_family = Some(font.family_name.clone());
                        }
                    } else {
                        state.style.text_font_family = None;
                    }
                }
                DrawCommand::TextStyle(style) => {
                    state.style.text_style = style;
                }
                DrawCommand::TextWeight(weight) => {
                    state.style.text_weight = Some(weight);
                }
                DrawCommand::TextVariation { tag, value } => {
                    if let Some(existing) = state
                        .style
                        .text_variations
                        .iter_mut()
                        .find(|(t, _)| *t == tag)
                    {
                        existing.1 = value;
                    } else {
                        state.style.text_variations.push((tag, value));
                    }
                }
                DrawCommand::ClearTextVariations => {
                    state.style.text_variations.clear();
                }
                DrawCommand::TextFeature { tag, value } => {
                    if let Some(existing) = state
                        .style
                        .text_features
                        .iter_mut()
                        .find(|(t, _)| *t == tag)
                    {
                        existing.1 = value;
                    } else {
                        state.style.text_features.push((tag, value));
                    }
                }
                DrawCommand::NoTextFeature { tag } => {
                    state.style.text_features.retain(|(t, _)| *t != tag);
                }
                DrawCommand::ClearTextFeatures => {
                    state.style.text_features.clear();
                }
                DrawCommand::TextSize(size) => {
                    state.style.text_size = size;
                    state.style.text_leading = None;
                }
                DrawCommand::TextAlign { h, v } => {
                    state.style.text_align_h = h;
                    state.style.text_align_v = v;
                }
                DrawCommand::TextLeading(leading) => {
                    state.style.text_leading = Some(leading);
                }
                DrawCommand::TextWrap(mode) => {
                    state.style.text_wrap = mode;
                }
                DrawCommand::TextGlyphColors(colors) => {
                    state.style.text_glyph_colors = Some(colors);
                }
                DrawCommand::Text {
                    content,
                    x,
                    y,
                    z,
                    max_w,
                    max_h,
                } => {
                    // rectMode applies to the bounding-box form
                    let (x, y, max_w, max_h) = if let (Some(w), Some(h)) = (max_w, max_h) {
                        let (bx, by, bw, bh) = apply_shape_mode(state.style.rect_mode, x, y, w, h);
                        (bx, by, Some(bw), Some(bh))
                    } else {
                        (x, y, max_w, max_h)
                    };

                    let mut text_params =
                        primitive::text::OwnedTextParams::from_render_state(&state, max_w, max_h);
                    // per-glyph colors apply to this one text() call only
                    text_params.glyph_colors = state.style.text_glyph_colors.take();
                    let text_cx = text_cx.clone();

                    if z != 0.0 {
                        state
                            .transform
                            .apply(Affine3A::from_translation(Vec3::new(0.0, 0.0, z)));
                    }

                    add_fill(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color| {
                            primitive::text::text(
                                mesh,
                                &content,
                                x,
                                y,
                                color,
                                &text_params.as_params(),
                                &text_cx,
                            );
                        },
                        &p_material_handles,
                    );

                    add_stroke(
                        &mut res,
                        &mut batch,
                        &state,
                        |mesh, color, weight| {
                            // per-glyph fill colors don't apply to the stroke
                            let mut params = text_params.as_params();
                            params.glyph_colors = None;
                            primitive::text::text_stroke(
                                mesh, &content, x, y, color, weight, &params, &text_cx,
                            );
                        },
                        &p_material_handles,
                    );

                    if z != 0.0 {
                        state
                            .transform
                            .apply(Affine3A::from_translation(Vec3::new(0.0, 0.0, -z)));
                    }
                }
            }
        }

        flush_batch(&mut res, &mut batch, &p_material_handles);
    }
}

pub fn activate_cameras(mut cameras: Query<(&mut Camera, Option<&Flush>)>) {
    for (mut camera, flush) in cameras.iter_mut() {
        let active = flush.is_some();
        camera.is_active = active;
    }
}

pub fn clear_transient_meshes(
    mut commands: Commands,
    surfaces: Query<&TransientMeshes, With<Flush>>,
) {
    for transient_meshes in surfaces.iter() {
        for &mesh_entity in transient_meshes.0.iter() {
            commands.entity(mesh_entity).despawn();
        }
    }
}

fn spawn_mesh(
    res: &mut RenderResources,
    batch: &mut BatchState,
    mesh: Mesh,
    z_offset: f32,
    material_handles: &Query<&UntypedMaterial>,
) {
    let Some(key) = &batch.material_key else {
        return;
    };

    let mesh_handle = res.meshes.add(mesh);

    let (transform, full) = place(batch.transform, z_offset);

    let material_handle = match key {
        MaterialKey::Custom {
            entity,
            blend_state,
        } => {
            let Some(untyped) = material_handles.get(*entity).ok() else {
                warn!("Custom material entity {:?} not found", entity);
                return;
            };
            clone_custom_material_with_blend(&mut res.custom_materials, &untyped.0, *blend_state)
        }
        _ => key.to_material_clipped(
            &mut res.materials,
            batch.draw_index as f32 * BATCH_INDEX_STEP * 2.0,
            batch.clip_rect,
        ),
    };

    let mut entity = res.commands.spawn((
        Mesh3d(mesh_handle),
        UntypedMaterial(material_handle),
        BelongsToGraphics(batch.graphics_entity),
        transform,
        batch.render_layers.clone(),
    ));
    if let Some(full) = full {
        entity.insert(full);
    }
}

fn needs_batch(batch: &BatchState, state: &RenderState, material_key: &MaterialKey) -> bool {
    let material_changed = batch.material_key.as_ref() != Some(material_key);
    let transform_changed = batch.transform != state.transform.current();
    let requires_separate_draws = state.style.blend_state.is_some();
    let clip_changed = batch.clip_rect != state.style.clip_rect;
    material_changed || transform_changed || requires_separate_draws || clip_changed
}

fn start_batch(
    res: &mut RenderResources,
    batch: &mut BatchState,
    state: &RenderState,
    material_key: MaterialKey,
    material_handles: &Query<&UntypedMaterial>,
) {
    flush_batch(res, batch, material_handles);
    batch.material_key = Some(material_key);
    batch.clip_rect = state.style.clip_rect;
    batch.transform = state.transform.current();
    batch.current_mesh = Some(empty_mesh());
}

fn apply_shape_mode(mode: ShapeMode, a: f32, b: f32, c: f32, d: f32) -> (f32, f32, f32, f32) {
    match mode {
        ShapeMode::Corner => (a, b, c, d),
        ShapeMode::Corners => (a, b, c - a, d - b),
        ShapeMode::Center => (a - c / 2.0, b - d / 2.0, c, d),
        ShapeMode::Radius => (a - c, b - d, c * 2.0, d * 2.0),
    }
}

fn clone_custom_material_with_blend(
    custom_materials: &mut Assets<CustomMaterial>,
    original: &UntypedHandle,
    blend_state: Option<BlendState>,
) -> UntypedHandle {
    match blend_state {
        None => original.clone(),
        Some(bs) => {
            let Ok(handle) = original.clone().try_typed::<CustomMaterial>() else {
                return original.clone();
            };
            let Some(original_mat) = custom_materials.get(&handle) else {
                return original.clone();
            };
            let mut variant = original_mat.clone();
            variant.blend_state = Some(bs);
            custom_materials.add(variant).untyped()
        }
    }
}

fn material_key_with_color(
    key: &MaterialKey,
    color: Color,
    blend_state: Option<BlendState>,
) -> MaterialKey {
    match key {
        MaterialKey::Color {
            background_image,
            uv_transform,
            ..
        } => MaterialKey::Color {
            transparent: color.alpha() < 1.0,
            background_image: background_image.clone(),
            uv_transform: *uv_transform,
            blend_state,
        },
        MaterialKey::Pbr { .. } => {
            let mut pbr = key.as_pbr();
            pbr.albedo = color.to_srgba().to_u8_array();
            pbr.blend_state = blend_state;
            pbr.into()
        }
        MaterialKey::Custom { entity, .. } => MaterialKey::Custom {
            entity: *entity,
            blend_state,
        },
    }
}

/// new `ParticlesMaterial` per call; not cached because per-frame alloc is cheap.
fn particles_fill_material(
    res: &mut RenderResources,
    buf_entity: Entity,
) -> Option<bevy::asset::UntypedHandle> {
    use crate::particles::material::{ParticlesExtension, ParticlesMaterial};

    let buf = res.particle_buffers.get(buf_entity).ok()?;
    let handle = res.particles_materials.add(ParticlesMaterial {
        base: StandardMaterial {
            base_color: Color::WHITE,
            perceptual_roughness: 0.4,
            metallic: 0.0,
            cull_mode: None,
            ..Default::default()
        },
        extension: ParticlesExtension {
            colors: Some(buf.handle.clone()),
            emissive_colors: None,
        },
    });
    Some(handle.untyped())
}

fn material_key_with_fill(state: &RenderState) -> MaterialKey {
    let color = state.style.fill.color().unwrap_or(Color::WHITE);
    material_key_with_color(&state.style.material_key, color, state.style.blend_state)
}

fn add_fill(
    res: &mut RenderResources,
    batch: &mut BatchState,
    state: &RenderState,
    tessellate: impl FnOnce(&mut Mesh, Color),
    material_handles: &Query<&UntypedMaterial>,
) {
    let Some(color) = state.style.fill.color() else {
        return;
    };
    let material_key =
        material_key_with_color(&state.style.material_key, color, state.style.blend_state);

    if needs_batch(batch, state, &material_key) {
        start_batch(res, batch, state, material_key, material_handles);
    }

    // a lit material holds the fill color itself, and is multiplied by that of the vertices
    let vertex_color = match batch.material_key {
        Some(MaterialKey::Pbr { .. }) => Color::WHITE,
        _ => color,
    };
    if let Some(ref mut mesh) = batch.current_mesh {
        tessellate(mesh, vertex_color);
    }
}

fn add_stroke(
    res: &mut RenderResources,
    batch: &mut BatchState,
    state: &RenderState,
    tessellate: impl FnOnce(&mut Mesh, Color, f32),
    material_handles: &Query<&UntypedMaterial>,
) {
    let Some(color) = state.style.stroke_color else {
        return;
    };
    let stroke_weight = state.style.stroke_weight;
    // strokes are never lit, like Processing's P3D: always the plain color material,
    // whatever material the fill uses (lights(), a custom material)
    let material_key = material_key_with_color(
        &MaterialKey::Color {
            transparent: false,
            background_image: None,
            uv_transform: bevy::math::Affine2::IDENTITY,
            blend_state: None,
        },
        color,
        state.style.blend_state,
    );

    if needs_batch(batch, state, &material_key) {
        start_batch(res, batch, state, material_key, material_handles);
    }

    if let Some(ref mut mesh) = batch.current_mesh {
        primitive::with_snapping(state.transform.current(), || {
            tessellate(mesh, color, stroke_weight)
        });
    }
}

fn flush_batch(
    res: &mut RenderResources,
    batch: &mut BatchState,
    material_handles: &Query<&UntypedMaterial>,
) {
    if let Some(mesh) = batch.current_mesh.take() {
        let z_offset = batch.z_dir * (batch.draw_index as f32 * BATCH_INDEX_STEP);
        spawn_mesh(res, batch, mesh, z_offset, material_handles);
        batch.draw_index += 1;
    }
    batch.material_key = None;
}

/// `edges` finds the edges to outline, if there is a stroke.
fn add_shape3d(
    res: &mut RenderResources,
    batch: &mut BatchState,
    state: &RenderState,
    mesh: Mesh,
    edges: impl FnOnce(&Mesh) -> Vec<outline::Edge>,
    material_handles: &Query<&UntypedMaterial>,
) {
    flush_batch(res, batch, material_handles);

    let edges = state
        .style
        .stroke_color
        .map(|_| edges(&mesh));
    if let Some(fill_color) = state.style.fill.color() {
        add_solid(res, batch, state, mesh, fill_color, material_handles);
    }
    if let Some(edges) = edges {
        add_outline(res, batch, state, || edges, material_handles);
    }
}

/// The edges of a 3D shape, in front of its faces.
fn add_outline(
    res: &mut RenderResources,
    batch: &mut BatchState,
    state: &RenderState,
    edges: impl FnOnce() -> Vec<outline::Edge>,
    material_handles: &Query<&UntypedMaterial>,
) {
    let Some(color) = state.style.stroke_color else {
        return;
    };
    let weight = state.style.stroke_weight;
    flush_batch(res, batch, material_handles);
    if weight.is_nan() || weight <= 0.0 {
        return;
    }
    let edges = edges();
    if edges.is_empty() {
        return;
    }

    let mut transform = state.transform.current();
    transform.translation.z += batch.z_dir * (batch.draw_index as f32 * BATCH_INDEX_STEP);
    let mesh = outline::outline_mesh(&edges, transform, &batch.view, weight, color);
    let key = MaterialKey::Color {
        transparent: color.alpha() < 1.0,
        background_image: None,
        uv_transform: Affine2::IDENTITY,
        blend_state: state.style.blend_state,
    };
    let material = key.to_material_clipped(
        &mut res.materials,
        batch.draw_index as f32 * BATCH_INDEX_STEP * 2.0,
        state.style.clip_rect,
    );
    res.commands.spawn((
        Mesh3d(res.meshes.add(mesh)),
        UntypedMaterial(material),
        BelongsToGraphics(batch.graphics_entity),
        Transform::from_matrix(batch.view.world_from_view.into()),
        batch.render_layers.clone(),
    ));
    batch.draw_index += 1;
}

fn add_solid(
    res: &mut RenderResources,
    batch: &mut BatchState,
    state: &RenderState,
    mesh: Mesh,
    fill_color: Color,
    material_handles: &Query<&UntypedMaterial>,
) {
    let mesh_handle = res.meshes.add(mesh);
    let material_handle = match &state.style.material_key {
        MaterialKey::Custom { entity, .. } => {
            let Some(untyped) = material_handles.get(*entity).ok() else {
                warn!("Custom material entity {:?} not found", entity);
                return;
            };
            clone_custom_material_with_blend(
                &mut res.custom_materials,
                &untyped.0,
                state.style.blend_state,
            )
        }
        // TODO: in 2d, we use vertex colors. `to_material` becomes complicated if we also encode
        // a base color in the material, so for simplicity we just create a new material here
        // that is unlit and uses the fill color as the base color
        MaterialKey::Color { .. } => {
            let base = StandardMaterial {
                base_color: fill_color,
                unlit: true,
                cull_mode: None,
                alpha_mode: if state.style.blend_state.is_some() || fill_color.alpha() < 1.0 {
                    AlphaMode::Blend
                } else {
                    AlphaMode::Opaque
                },
                ..default()
            };
            let mut base = base;
            let depth_test = material::depth_test_override(&mut base);
            let extended = ProcessingExtendedMaterial {
                base,
                extension: ProcessingMaterial {
                    blend_state: state.style.blend_state,
                    depth_write: depth_test.map(|_| false),
                    depth_test,
                    clip_rect: crate::render::material::clip_vec(state.style.clip_rect),
                },
            };
            res.materials.add(extended).untyped()
        }
        _ => {
            let key = material_key_with_fill(state);
            key.to_material(&mut res.materials)
        }
    };

    let z_offset = batch.z_dir * (batch.draw_index as f32 * BATCH_INDEX_STEP);
    let (transform, full) = place(state.transform.current(), z_offset);

    let mut entity = res.commands.spawn((
        Mesh3d(mesh_handle),
        UntypedMaterial(material_handle),
        BelongsToGraphics(batch.graphics_entity),
        transform,
        batch.render_layers.clone(),
    ));

    if let Some(full) = full {
        entity.insert(full);
    }

    batch.draw_index += 1;
}

/// fullscreen quad built by transforming NDC corners by the inverse clip-from-world matrix,
/// so the vertex shader's `clip_from_world` brings them back to NDC.
fn create_ndc_background_quad(world_from_clip: Mat4, color: Color, with_uvs: bool) -> Mesh {
    use bevy::asset::RenderAssetUsages;
    use bevy::mesh::{Indices, PrimitiveTopology};

    let ndc_z = f32::EPSILON;
    let ndc_corners = [
        Vec4::new(-1.0, -1.0, ndc_z, 1.0), // bl
        Vec4::new(1.0, -1.0, ndc_z, 1.0),  // br
        Vec4::new(1.0, 1.0, ndc_z, 1.0),   // tr
        Vec4::new(-1.0, 1.0, ndc_z, 1.0),  // tl
    ];

    let world_positions: Vec<[f32; 3]> = ndc_corners
        .iter()
        .map(|ndc| {
            let world = world_from_clip * *ndc;
            [world.x / world.w, world.y / world.w, world.z / world.w]
        })
        .collect();

    let uvs: Vec<[f32; 2]> = vec![
        [0.0, 1.0], // bl
        [1.0, 1.0], // br
        [1.0, 0.0], // tr
        [0.0, 0.0], // tl
    ];

    let color_array: [f32; 4] = color.to_linear().to_f32_array();
    let colors: Vec<[f32; 4]> = vec![color_array; 4];

    let indices: Vec<u32> = vec![0, 1, 2, 0, 2, 3];

    let mut mesh = Mesh::new(
        PrimitiveTopology::TriangleList,
        RenderAssetUsages::default(),
    );

    mesh.insert_attribute(Mesh::ATTRIBUTE_POSITION, world_positions);
    mesh.insert_attribute(Mesh::ATTRIBUTE_COLOR, colors);
    if with_uvs {
        mesh.insert_attribute(Mesh::ATTRIBUTE_UV_0, uvs);
    }
    mesh.insert_indices(Indices::U32(indices));

    mesh
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_transform_is_kept_whole() {
        let turned =
            Affine3A::from_rotation_z(0.7) * Affine3A::from_scale(Vec3::new(2.0, 3.0, 1.0));
        assert!(place(turned, 0.0).1.is_none());
        assert!(
            place(Affine3A::from_scale(Vec3::new(-1.0, 1.0, 1.0)), 0.0)
                .1
                .is_none()
        );

        let stretched =
            Affine3A::from_scale(Vec3::new(2.0, 1.0, 1.0)) * Affine3A::from_rotation_z(0.7);
        for skewed in [stretched, transform::shear_x(0.5), transform::shear_y(-0.5)] {
            let full = place(skewed, -0.5)
                .1
                .expect("a Transform can't hold a shear")
                .0;
            assert_eq!(full.matrix3, skewed.matrix3);
            assert_eq!(full.translation.z, -0.5);
        }
    }
}
