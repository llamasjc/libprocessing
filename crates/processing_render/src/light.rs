//! A light in Processing
//!

use bevy::{camera::visibility::RenderLayers, prelude::*};

use crate::{error::ProcessingError, graphics::Graphics};

pub struct LightPlugin;

impl Plugin for LightPlugin {
    fn build(&self, _app: &mut App) {}
}

pub fn set_ambient(
    In((entity, color, brightness)): In<(Entity, Color, f32)>,
    mut commands: Commands,
    graphics: Query<(), With<Graphics>>,
) -> Result<(), ProcessingError> {
    graphics.get(entity).map_err(|_| ProcessingError::GraphicsNotFound)?;
    commands.entity(entity).insert(AmbientLight {
        color,
        brightness,
        ..default()
    });
    Ok(())
}

pub fn create_directional(
    In((entity, color, illuminance)): In<(Entity, Color, f32)>,
    mut commands: Commands,
    graphics: Query<&RenderLayers, With<Graphics>>,
) -> Result<Entity, ProcessingError> {
    let layer = graphics
        .get(entity)
        .map_err(|_| ProcessingError::GraphicsNotFound)?;
    Ok(commands
        .spawn((
            DirectionalLight {
                illuminance,
                color,
                ..default()
            },
            layer.clone(),
        ))
        .id())
}

pub fn create_point(
    In((entity, color, intensity, range, radius)): In<(Entity, Color, f32, f32, f32)>,
    mut commands: Commands,
    graphics: Query<&RenderLayers, With<Graphics>>,
) -> Result<Entity, ProcessingError> {
    let layer = graphics
        .get(entity)
        .map_err(|_| ProcessingError::GraphicsNotFound)?;
    Ok(commands
        .spawn((
            PointLight {
                intensity,
                color,
                range,
                radius,
                ..default()
            },
            layer.clone(),
        ))
        .id())
}

/// Just under a right angle.
const MAX_SPOT_ANGLE: f32 = 1.55;

pub fn create_spot(
    In((entity, color, intensity, range, radius, inner_angle, outer_angle)): In<(
        Entity,
        Color,
        f32,
        f32,
        f32,
        f32,
        f32,
    )>,
    mut commands: Commands,
    graphics: Query<&RenderLayers, With<Graphics>>,
) -> Result<Entity, ProcessingError> {
    let layer = graphics
        .get(entity)
        .map_err(|_| ProcessingError::GraphicsNotFound)?;
    // Processing's examples ask for PI/2, at which Bevy's spot light stops lighting anything.
    let outer_angle = outer_angle.min(MAX_SPOT_ANGLE);
    let inner_angle = inner_angle.min(outer_angle);
    Ok(commands
        .spawn((
            SpotLight {
                color,
                intensity,
                range,
                radius,
                inner_angle,
                outer_angle,
                ..default()
            },
            layer.clone(),
        ))
        .id())
}
