//! Gives every canvas textures of its own.
//!
//! A canvas keeps its picture from frame to frame in the texture its camera draws to. Bevy takes
//! those textures from a cache, where any two cameras that aren't drawn in the same update can get
//! the same one, and where one that isn't used for three updates is thrown away. So two buffers of
//! the same size would draw over each other, and a buffer that is drawn once would lose its picture.
use std::collections::HashMap;

use bevy::{
    camera::CameraMainTextureUsages,
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems,
        camera::ExtractedCamera,
        render_asset::prepare_assets,
        render_resource::TextureUsages,
        texture::{GpuImage, TextureCache},
        view::{prepare_view_attachments, prepare_view_targets},
    },
};

pub struct CanvasTexturesPlugin;

impl Plugin for CanvasTexturesPlugin {
    fn build(&self, app: &mut App) {
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.init_resource::<CanvasTextures>().add_systems(
                Render,
                prepare_canvas_targets
                    .in_set(RenderSystems::PrepareViews)
                    .after(prepare_view_attachments)
                    .after(prepare_assets::<GpuImage>)
                    .before(prepare_view_targets),
            );
        }
    }
}

/// The textures of each canvas, by its camera in the render world.
#[derive(Resource, Default)]
struct CanvasTextures(HashMap<Entity, TextureCache>);

/// Does what Bevy's `prepare_view_targets` does, by running it for one camera at a time with that
/// camera's own textures. It finds the cameras by their [`CameraMainTextureUsages`], so those are
/// taken off, also from the run that Bevy itself does next. They are back at the next update.
fn prepare_canvas_targets(
    world: &mut World,
    cameras: &mut QueryState<(Entity, &CameraMainTextureUsages), With<ExtractedCamera>>,
) {
    let cameras: Vec<(Entity, TextureUsages)> = cameras
        .iter(world)
        .map(|(entity, usages)| (entity, usages.0))
        .collect();
    for (camera, _) in &cameras {
        world
            .entity_mut(*camera)
            .remove::<CameraMainTextureUsages>();
    }

    let mut canvases = world
        .remove_resource::<CanvasTextures>()
        .unwrap_or_default();
    canvases
        .0
        .retain(|camera, _| world.get_entity(*camera).is_ok());
    for (camera, usages) in cameras {
        let own = canvases.0.entry(camera).or_default();
        own.update();
        world
            .entity_mut(camera)
            .insert(CameraMainTextureUsages(usages));
        std::mem::swap(own, &mut world.resource_mut::<TextureCache>());
        if let Err(e) = world.run_system_cached(prepare_view_targets) {
            error!("Could not prepare a canvas: {e}");
        }
        std::mem::swap(own, &mut world.resource_mut::<TextureCache>());
        world.entity_mut(camera).remove::<CameraMainTextureUsages>();
    }
    world.insert_resource(canvases);
}
