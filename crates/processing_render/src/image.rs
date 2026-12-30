//! An image in Processing is a 2D texture that can be used for rendering.
//!
//! It can be created from raw pixel data, loaded from disk, resized, and read back to CPU memory.
use std::path::PathBuf;
use std::sync::LazyLock;

use bevy::{
    asset::{
        AssetPath, LoadState, RenderAssetUsages, handle_internal_asset_events,
        io::{AssetSourceId, embedded::GetAssetServer},
    },
    ecs::system::RunSystemOnce,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::{
        RenderApp,
        render_asset::RenderAssets,
        render_resource::{
            Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Extent3d, MapMode,
            Origin3d, PollType, TexelCopyBufferInfo, TexelCopyBufferLayout, TexelCopyTextureInfo,
            Texture, TextureDimension, TextureFormat, TextureUsages,
        },
        renderer::{RenderDevice, RenderQueue},
        texture::GpuImage,
    },
};
use half::f16;

use crate::{pixel_cache::PixelCache, render::command::CommandBuffer};
use processing_core::config::{Config, ConfigKey};
use processing_core::error::{ProcessingError, Result};

pub struct ImagePlugin;

impl Plugin for ImagePlugin {
    fn build(&self, app: &mut App) {
        if let Some(render_app) = app.get_sub_app_mut(RenderApp) {
            render_app.init_resource::<BlitterCache>();
        }
    }
}

/// Where a blit reads its source pixels: another image, or a graphics render
/// target (via its render-world `ViewTarget`).
pub enum BlitSource {
    Image(Handle<bevy::image::Image>),
    Graphics(Entity),
}

/// Caches one `wgpu::util::TextureBlitter` per destination texture format. Lives
/// in the render world; blitters are cheap to reuse and expensive to rebuild.
#[derive(Resource, Default)]
pub struct BlitterCache {
    blitters: std::collections::HashMap<TextureFormat, wgpu::util::TextureBlitter>,
}

/// Blit `source` into the destination image (a sampling copy: handles differing
/// size and format, unlike a raw `copy_texture_to_texture`). Runs in the render
/// world; the destination image's texture is used as the render target.
pub fn blit(
    In((dst_handle, source)): In<(Handle<bevy::image::Image>, BlitSource)>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
    gpu_images: Res<RenderAssets<GpuImage>>,
    view_targets: Query<(
        &bevy::render::sync_world::MainEntity,
        &bevy::render::view::ViewTarget,
    )>,
    mut cache: ResMut<BlitterCache>,
) -> Result<()> {
    let dst = gpu_images
        .get(&dst_handle)
        .ok_or(ProcessingError::ImageNotFound)?;
    let dst_view: &wgpu::TextureView = &dst.texture_view;
    let format = dst.texture_descriptor.format;

    let src_view: &wgpu::TextureView = match &source {
        BlitSource::Image(handle) => {
            &gpu_images
                .get(handle)
                .ok_or(ProcessingError::ImageNotFound)?
                .texture_view
        }
        BlitSource::Graphics(entity) => view_targets
            .iter()
            .find(|(main, _)| ***main == *entity)
            .map(|(_, vt)| vt.main_texture_view())
            .ok_or(ProcessingError::GraphicsNotFound)?,
    };

    let device = render_device.wgpu_device();
    let blitter = cache
        .blitters
        .entry(format)
        .or_insert_with(|| wgpu::util::TextureBlitter::new(device, format));

    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("processing_blit"),
    });
    blitter.copy(device, &mut encoder, src_view, dst_view);
    render_queue.submit(std::iter::once(encoder.finish()));
    Ok(())
}

#[derive(Component)]
#[relationship(relationship_target = LinkedImageTarget)]
pub struct LinkedImage(pub Entity);

#[derive(Component)]
#[relationship_target(relationship = LinkedImage)]
pub struct LinkedImageTarget(Entity);

#[derive(Component)]
pub struct Image {
    pub handle: Handle<bevy::image::Image>,
    readback_buffer: Buffer,
    pub texture_format: TextureFormat,
    pub size: Extent3d,
}

pub fn create(
    In((size, data, texture_format)): In<(Extent3d, Vec<u8>, TextureFormat)>,
    mut commands: Commands,
    mut images: ResMut<Assets<bevy::image::Image>>,
    render_device: Res<RenderDevice>,
) -> Entity {
    let mut image = bevy::image::Image::new(
        size,
        TextureDimension::D2,
        data,
        texture_format,
        RenderAssetUsages::all(),
    );
    // we need to mark this as a render attachment so it can be used as a render target for
    // drawing and readback
    image.texture_descriptor.usage |= TextureUsages::RENDER_ATTACHMENT;

    let handle = images.add(image);
    let readback_buffer = create_readback_buffer(
        &render_device,
        size.width,
        size.height,
        texture_format,
        "Image Readback Buffer",
    )
    .expect("Failed to create readback buffer");

    commands
        .spawn((Image {
            handle: handle.clone(),
            readback_buffer,
            texture_format,
            size,
        },))
        .id()
}

pub fn load_start(world: &mut World, path: PathBuf) -> Handle<bevy::image::Image> {
    world.get_asset_server().load(path)
}

pub fn is_loaded(world: &World, handle: &Handle<bevy::image::Image>) -> bool {
    matches!(
        world.get_asset_server().load_state(handle),
        LoadState::Loaded
    )
}

pub fn from_handle(
    In(handle): In<Handle<bevy::image::Image>>,
    world: &mut World,
) -> Result<Entity> {
    let images = world.resource::<Assets<bevy::image::Image>>();
    let image = images.get(&handle).ok_or(ProcessingError::ImageNotFound)?;

    let size = image.texture_descriptor.size;
    let texture_format = image.texture_descriptor.format;

    let render_device = world.resource::<RenderDevice>();
    let readback_buffer = create_readback_buffer(
        render_device,
        size.width,
        size.height,
        texture_format,
        "Image Readback Buffer",
    )?;

    Ok(world
        .spawn(Image {
            handle: handle.clone(),
            readback_buffer,
            texture_format,
            size,
        })
        .id())
}

pub fn load(In(path): In<PathBuf>, world: &mut World) -> Result<Entity> {
    let config = world.resource_mut::<Config>();
    let path: AssetPath = match config.get(ConfigKey::AssetRootPath) {
        Some(_) => {
            AssetPath::from_path_buf(path).with_source(AssetSourceId::from("assets_directory"))
        }
        None => AssetPath::from_path_buf(path),
    };

    let handle: Handle<bevy::image::Image> = world.get_asset_server().load(path);

    while let LoadState::Loading = world.get_asset_server().load_state(&handle) {
        world.run_system_once(handle_internal_asset_events).unwrap();
    }
    let mut images = world.resource_mut::<Assets<bevy::image::Image>>();
    // The asset server hands out one image per file. Every load gets its own copy, so that
    // changing one leaves the others alone.
    let mut image = images
        .get(&handle)
        .ok_or(ProcessingError::ImageNotFound)?
        .clone();
    to_8_bits(&mut image);
    let handle = images.add(image);
    let image = images.get(&handle).ok_or(ProcessingError::ImageNotFound)?;

    let size = image.texture_descriptor.size;
    let texture_format = image.texture_descriptor.format;

    let render_device = world.resource::<RenderDevice>();
    let readback_buffer = create_readback_buffer(
        render_device,
        size.width,
        size.height,
        texture_format,
        "Image Readback Buffer",
    )?;

    Ok(world
        .spawn(Image {
            handle: handle.clone(),
            readback_buffer,
            texture_format,
            size,
        })
        .id())
}

/// Files with 16 bits per channel decode to texture formats that can't be drawn or read back here.
fn to_8_bits(image: &mut bevy::image::Image) {
    let channels = match image.texture_descriptor.format {
        TextureFormat::R16Uint => 1,
        TextureFormat::Rg16Uint => 2,
        TextureFormat::Rgba16Unorm => 4,
        _ => return,
    };
    let Some(data) = &image.data else {
        return;
    };
    let byte = |c: &[u8]| ((u16::from_ne_bytes([c[0], c[1]]) as u32 * 255 + 32767) / 65535) as u8;
    let rgba = data
        .chunks_exact(2 * channels)
        .flat_map(|px| {
            let at = |i: usize| byte(&px[2 * i..]);
            match channels {
                1 => [at(0), at(0), at(0), 255],
                2 => [at(0), at(0), at(0), at(1)],
                _ => [at(0), at(1), at(2), at(3)],
            }
        })
        .collect();
    image.data = Some(rgba);
    image.texture_descriptor.format = TextureFormat::Rgba8UnormSrgb;
}

/// `resize(w, 0)` and `resize(0, h)` keep the proportions, as in Processing.
fn fit_size(old: Extent3d, new: Extent3d) -> Extent3d {
    let scaled = |side: u32, by: u32, of: u32| {
        ((side as f32 * by as f32 / of.max(1) as f32).round() as u32).max(1)
    };
    let (width, height) = match (new.width, new.height) {
        (0, 0) => (old.width, old.height),
        (0, h) => (scaled(old.width, h, old.height), h),
        (w, 0) => (w, scaled(old.height, w, old.width)),
        size => size,
    };
    Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

/// For each of `new` pixels along a side, the `old` ones it is made of and how much of each:
/// all those under it when shrinking, the nearest two when growing.
fn resample_weights(old: usize, new: usize) -> Vec<Vec<(usize, f32)>> {
    let scale = old as f32 / new as f32;
    (0..new)
        .map(|i| {
            if scale > 1.0 {
                let (from, to) = (i as f32 * scale, (i + 1) as f32 * scale);
                (from as usize..(to.ceil() as usize).min(old))
                    .map(|j| (j, (to.min(j as f32 + 1.0) - from.max(j as f32)) / scale))
                    .filter(|&(_, weight)| weight > 0.0)
                    .collect()
            } else {
                let at = ((i as f32 + 0.5) * scale - 0.5).clamp(0.0, (old - 1) as f32);
                let j = at as usize;
                let part = at - j as f32;
                vec![(j, 1.0 - part), ((j + 1).min(old - 1), part)]
            }
        })
        .collect()
}

/// Scale pixels to a new size. Screen values are mixed, weighed by alpha, so that see-through
/// pixels don't darken the edges.
fn resample(pixels: &[LinearRgba], old: (usize, usize), new: (usize, usize)) -> Vec<LinearRgba> {
    let source: Vec<Vec4> = pixels
        .iter()
        .map(|p| {
            let c = Srgba::from(*p);
            Vec4::new(
                c.red * c.alpha,
                c.green * c.alpha,
                c.blue * c.alpha,
                c.alpha,
            )
        })
        .collect();
    let (columns, rows) = (
        resample_weights(old.0, new.0),
        resample_weights(old.1, new.1),
    );
    // each row to its new width, then each column to its new height
    let mut wide = Vec::with_capacity(new.0 * old.1);
    for row in source.chunks_exact(old.0) {
        wide.extend(
            columns
                .iter()
                .map(|parts| parts.iter().map(|&(x, w)| row[x] * w).sum::<Vec4>()),
        );
    }
    let mut out = Vec::with_capacity(new.0 * new.1);
    for parts in &rows {
        for x in 0..new.0 {
            let c: Vec4 = parts.iter().map(|&(y, w)| wide[y * new.0 + x] * w).sum();
            let alpha = c.w.max(f32::EPSILON);
            out.push(Srgba::new(c.x / alpha, c.y / alpha, c.z / alpha, c.w).into());
        }
    }
    out
}

/// Scale an image to a new size. `pixels` is what it holds now.
pub fn resize(
    In((entity, new_size, pixels)): In<(Entity, Extent3d, Vec<LinearRgba>)>,
    mut p_images: Query<&mut Image>,
    mut images: ResMut<Assets<bevy::image::Image>>,
    render_device: Res<RenderDevice>,
) -> Result<()> {
    let mut p_image = p_images
        .get_mut(entity)
        .map_err(|_| ProcessingError::ImageNotFound)?;

    let old_size = p_image.size;
    let new_size = fit_size(old_size, new_size);
    let scaled = resample(
        &pixels,
        (old_size.width as usize, old_size.height as usize),
        (new_size.width as usize, new_size.height as usize),
    );
    let data = pixels_to_bytes(&scaled, p_image.texture_format)?;
    let mut image = images
        .get_mut(&p_image.handle)
        .ok_or(ProcessingError::ImageNotFound)?;
    image.texture_descriptor.size = new_size;
    image.data = Some(data);
    drop(image);

    p_image.readback_buffer = create_readback_buffer(
        &render_device,
        new_size.width,
        new_size.height,
        p_image.texture_format,
        "Image Readback Buffer",
    )?;
    p_image.size = new_size;

    Ok(())
}

pub fn readback(
    In((entity, texture)): In<(Entity, Texture)>,
    p_images: Query<&Image>,
    mut images: ResMut<Assets<bevy::image::Image>>,
    render_device: Res<RenderDevice>,
    render_queue: ResMut<RenderQueue>,
) -> Result<PixelCache> {
    let p_image = p_images
        .get(entity)
        .map_err(|_| ProcessingError::ImageNotFound)?;

    let mut encoder = render_device.create_command_encoder(&CommandEncoderDescriptor::default());

    let px_size = pixel_size(p_image.texture_format)?;
    let padded_bytes_per_row =
        RenderDevice::align_copy_bytes_per_row(p_image.size.width as usize * px_size);

    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &p_image.readback_buffer,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(
                    std::num::NonZero::<u32>::new(padded_bytes_per_row as u32)
                        .unwrap()
                        .into(),
                ),
                rows_per_image: None,
            },
        },
        p_image.size,
    );

    render_queue.submit(std::iter::once(encoder.finish()));

    let buffer_slice = p_image.readback_buffer.slice(..);

    let (s, r) = crossbeam_channel::bounded(1);

    buffer_slice.map_async(MapMode::Read, move |r| match r {
        Ok(r) => s.send(r).expect("Failed to send map update"),
        Err(err) => panic!("Failed to map buffer {err}"),
    });

    render_device
        .poll(PollType::wait_indefinitely())
        .expect("Failed to poll device for map async");

    r.recv().expect("Failed to receive the map_async message");

    let data = {
        let mapped = buffer_slice.get_mapped_range();
        strip_row_padding(
            &mapped,
            p_image.size.width as usize * px_size,
            padded_bytes_per_row,
        )
    };

    p_image.readback_buffer.unmap();

    // Refresh the CPU copy without marking the asset as changed. The GPU already has these
    // pixels, and a new upload would replace anything written to the texture after this read.
    let image = images
        .get_mut_untracked(&p_image.handle)
        .ok_or(ProcessingError::ImageNotFound)?;
    if image.data.as_ref().is_none_or(|d| d.len() == data.len()) {
        image.data = Some(data.clone());
    }

    Ok(PixelCache {
        bytes: data,
        format: p_image.texture_format,
        width: p_image.size.width,
        height: p_image.size.height,
    })
}

pub fn update_region_write(
    In((entity, texture, x, y, width, height, data, px_size)): In<(
        Entity,
        Texture,
        u32,
        u32,
        u32,
        u32,
        Vec<u8>,
        u32,
    )>,
    p_images: Query<&Image>,
    mut images: ResMut<Assets<bevy::image::Image>>,
    mut caches: Query<&mut PixelCache>,
    render_queue: Res<RenderQueue>,
) -> Result<()> {
    let p_image = p_images
        .get(entity)
        .map_err(|_| ProcessingError::ImageNotFound)?;

    if x + width > p_image.size.width || y + height > p_image.size.height {
        return Err(ProcessingError::InvalidArgument(format!(
            "Region ({}, {}, {}, {}) exceeds image bounds ({}, {})",
            x, y, width, height, p_image.size.width, p_image.size.height
        )));
    }

    let bytes_per_row = width * px_size;

    render_queue.write_texture(
        TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: Origin3d { x, y, z: 0 },
            aspect: Default::default(),
        },
        &data,
        TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(bytes_per_row),
            rows_per_image: None,
        },
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
    );

    if let Ok(mut cache) = caches.get_mut(entity) {
        cache.write(x, y, width, px_size, &data);
    }

    // Keep the CPU copy in step, so that a later upload of the asset (a new sampler, a resize)
    // does not bring back the old pixels.
    if let Some(cpu) = images
        .get_mut_untracked(&p_image.handle)
        .and_then(|image| image.data.as_mut())
    {
        let image_row = p_image.size.width as usize * px_size as usize;
        if cpu.len() == image_row * p_image.size.height as usize {
            copy_region(
                cpu,
                image_row,
                x as usize * px_size as usize,
                y as usize,
                &data,
                bytes_per_row as usize,
            );
        }
    }

    Ok(())
}

/// Copy tightly packed `region` rows into `dst`, whose rows are `dst_row` bytes long, starting
/// `x_offset` bytes into row `y`.
pub(crate) fn copy_region(
    dst: &mut [u8],
    dst_row: usize,
    x_offset: usize,
    y: usize,
    region: &[u8],
    region_row: usize,
) {
    if region_row == 0 {
        return;
    }
    for (i, row) in region.chunks_exact(region_row).enumerate() {
        let start = (y + i) * dst_row + x_offset;
        dst[start..start + region_row].copy_from_slice(row);
    }
}

/// Drop the padding that GPU copies add to the end of each row.
fn strip_row_padding(data: &[u8], bytes_per_row: usize, padded_bytes_per_row: usize) -> Vec<u8> {
    if bytes_per_row == padded_bytes_per_row {
        return data.to_vec();
    }
    data.chunks_exact(padded_bytes_per_row)
        .flat_map(|row| &row[..bytes_per_row])
        .copied()
        .collect()
}

pub fn prepare_update_region(
    world: &World,
    entity: Entity,
    width: u32,
    height: u32,
    pixels: &[LinearRgba],
) -> Result<(Vec<u8>, u32)> {
    let expected_count = (width * height) as usize;
    if pixels.len() != expected_count {
        return Err(ProcessingError::InvalidArgument(format!(
            "Expected {} pixels for {}x{} region, got {}",
            expected_count,
            width,
            height,
            pixels.len()
        )));
    }

    let p_image = world
        .get::<Image>(entity)
        .ok_or(ProcessingError::ImageNotFound)?;
    let px_size = pixel_size(p_image.texture_format)? as u32;
    let data = pixels_to_bytes(pixels, p_image.texture_format)?;

    Ok((data, px_size))
}

/// Get the pixel dimensions `(width, height)` of an image.
pub fn dimensions(In(entity): In<Entity>, p_images: Query<&Image>) -> Result<(u32, u32)> {
    let p_image = p_images
        .get(entity)
        .map_err(|_| ProcessingError::ImageNotFound)?;
    Ok((p_image.size.width, p_image.size.height))
}

pub fn destroy(
    In(entity): In<Entity>,
    mut commands: Commands,
    p_images: Query<&Image>,
    waiting: Query<&CommandBuffer>,
) -> Result<()> {
    p_images
        .get(entity)
        .map_err(|_| ProcessingError::ImageNotFound)?;

    if is_waited_for(entity, &waiting) {
        commands.entity(entity).insert(Discarded);
    } else {
        commands.entity(entity).despawn();
    }
    Ok(())
}

/// An image its owner is done with, but that a canvas has yet to draw.
#[derive(Component)]
pub struct Discarded;

fn is_waited_for(entity: Entity, waiting: &Query<&CommandBuffer>) -> bool {
    waiting
        .iter()
        .any(|buffer| buffer.commands.iter().any(|cmd| cmd.uses_image(entity)))
}

/// Frees the [`Discarded`] images that have been drawn by now.
pub fn free_discarded(
    mut commands: Commands,
    discarded: Query<Entity, With<Discarded>>,
    waiting: Query<&CommandBuffer>,
) {
    for entity in &discarded {
        if !is_waited_for(entity, &waiting) {
            commands.entity(entity).despawn();
        }
    }
}

/// Get the size in bytes of a single pixel for the given texture format.
pub fn pixel_size(format: TextureFormat) -> Result<usize> {
    match format {
        TextureFormat::Rgba8Unorm | TextureFormat::Rgba8UnormSrgb => Ok(4),
        TextureFormat::Rgba16Float => Ok(8),
        TextureFormat::Rgba32Float => Ok(16),
        _ => Err(ProcessingError::UnsupportedTextureFormat),
    }
}

/// Linear value of every sRGB-encoded byte.
static SRGB_TO_LINEAR: LazyLock<[f32; 256]> =
    LazyLock::new(|| std::array::from_fn(|i| Srgba::gamma_function(i as f32 / 255.0)));

/// Convert LinearRgba pixels to raw bytes in the specified texture format. The bytes of an sRGB
/// format are sRGB-encoded, as the GPU expects.
pub fn pixels_to_bytes(pixels: &[LinearRgba], format: TextureFormat) -> Result<Vec<u8>> {
    match format {
        TextureFormat::Rgba8Unorm => Ok(pixels.iter().flat_map(|p| p.to_u8_array()).collect()),
        TextureFormat::Rgba8UnormSrgb => Ok(pixels
            .iter()
            .flat_map(|p| Srgba::from(*p).to_u8_array())
            .collect()),
        TextureFormat::Rgba16Float => Ok(pixels
            .iter()
            .flat_map(|p| {
                let [r, g, b, a] = p.to_f32_array();
                [
                    f16::from_f32(r).to_bits().to_le_bytes(),
                    f16::from_f32(g).to_bits().to_le_bytes(),
                    f16::from_f32(b).to_bits().to_le_bytes(),
                    f16::from_f32(a).to_bits().to_le_bytes(),
                ]
                .into_iter()
                .flatten()
            })
            .collect()),
        TextureFormat::Rgba32Float => Ok(pixels
            .iter()
            .flat_map(|p| {
                let [r, g, b, a] = p.to_f32_array();
                [
                    r.to_le_bytes(),
                    g.to_le_bytes(),
                    b.to_le_bytes(),
                    a.to_le_bytes(),
                ]
                .into_iter()
                .flatten()
            })
            .collect()),
        _ => Err(ProcessingError::UnsupportedTextureFormat),
    }
}

/// Convert raw bytes to LinearRgba pixels based on the texture format. The bytes of an sRGB
/// format are decoded to linear values.
/// Handles row padding, data should come from a GPU texture readback with proper alignment.
pub fn bytes_to_pixels(
    data: &[u8],
    format: TextureFormat,
    width: u32,
    height: u32,
    padded_bytes_per_row: usize,
) -> Result<Vec<LinearRgba>> {
    let px_size = pixel_size(format)?;
    let bytes_per_row = width as usize * px_size;

    let pixels = match format {
        TextureFormat::Rgba8UnormSrgb => {
            let to_linear = &*SRGB_TO_LINEAR;
            let mut pixels = Vec::with_capacity(width as usize * height as usize);
            for row in data
                .chunks_exact(padded_bytes_per_row)
                .take(height as usize)
            {
                pixels.extend(row[..bytes_per_row].as_chunks::<4>().0.iter().map(
                    |&[r, g, b, a]| LinearRgba {
                        red: to_linear[r as usize],
                        green: to_linear[g as usize],
                        blue: to_linear[b as usize],
                        alpha: a as f32 / 255.0,
                    },
                ));
            }
            pixels
        }
        TextureFormat::Rgba8Unorm => data
            .chunks_exact(padded_bytes_per_row)
            .take(height as usize)
            .flat_map(|row| {
                row[..bytes_per_row].chunks_exact(px_size).map(|chunk| {
                    LinearRgba::from_u8_array([chunk[0], chunk[1], chunk[2], chunk[3]])
                })
            })
            .collect(),
        TextureFormat::Rgba16Float => data
            .chunks_exact(padded_bytes_per_row)
            .take(height as usize)
            .flat_map(|row| {
                row[..bytes_per_row].chunks_exact(px_size).map(|chunk| {
                    let r = f16::from_bits(u16::from_le_bytes([chunk[0], chunk[1]])).to_f32();
                    let g = f16::from_bits(u16::from_le_bytes([chunk[2], chunk[3]])).to_f32();
                    let b = f16::from_bits(u16::from_le_bytes([chunk[4], chunk[5]])).to_f32();
                    let a = f16::from_bits(u16::from_le_bytes([chunk[6], chunk[7]])).to_f32();
                    LinearRgba::from_f32_array([r, g, b, a])
                })
            })
            .collect(),
        TextureFormat::Rgba32Float => data
            .chunks_exact(padded_bytes_per_row)
            .take(height as usize)
            .flat_map(|row| {
                row[..bytes_per_row].chunks_exact(px_size).map(|chunk| {
                    let r = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                    let g = f32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]);
                    let b = f32::from_le_bytes([chunk[8], chunk[9], chunk[10], chunk[11]]);
                    let a = f32::from_le_bytes([chunk[12], chunk[13], chunk[14], chunk[15]]);
                    LinearRgba::from_f32_array([r, g, b, a])
                })
            })
            .collect(),
        // TODO: Handle more formats as needed
        _ => return Err(ProcessingError::UnsupportedTextureFormat),
    };

    Ok(pixels)
}

/// Create a readback buffer for the given texture dimensions and format.
pub fn create_readback_buffer(
    render_device: &RenderDevice,
    width: u32,
    height: u32,
    format: TextureFormat,
    label: &str,
) -> Result<Buffer> {
    let px_size = pixel_size(format)?;
    let padded_bytes_per_row = RenderDevice::align_copy_bytes_per_row(width as usize * px_size);
    let buffer_size = padded_bytes_per_row as u64 * height as u64;

    Ok(render_device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: buffer_size,
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    }))
}

pub fn set_sampler(
    In((entity, filter, wrap_x, wrap_y)): In<(Entity, u8, u8, u8)>,
    p_images: Query<&Image>,
    mut images: ResMut<Assets<bevy::image::Image>>,
) -> Result<()> {
    let p_image = p_images
        .get(entity)
        .map_err(|_| ProcessingError::ImageNotFound)?;

    let mut image = images
        .get_mut(&p_image.handle)
        .ok_or(ProcessingError::ImageNotFound)?;

    let filter_mode = match filter {
        0 => ImageFilterMode::Linear,
        1 => ImageFilterMode::Nearest,
        _ => {
            return Err(ProcessingError::InvalidArgument(format!(
                "unknown filter mode: {filter}"
            )));
        }
    };

    let addr_mode = |v: u8| match v {
        0 => Ok(ImageAddressMode::ClampToEdge),
        1 => Ok(ImageAddressMode::Repeat),
        2 => Ok(ImageAddressMode::MirrorRepeat),
        _ => Err(ProcessingError::InvalidArgument(format!(
            "unknown wrap mode: {v}"
        ))),
    };

    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        mag_filter: filter_mode,
        min_filter: filter_mode,
        mipmap_filter: filter_mode,
        address_mode_u: addr_mode(wrap_x)?,
        address_mode_v: addr_mode(wrap_y)?,
        ..Default::default()
    });

    Ok(())
}

/// The texture of an image. One that was made or resized since the last update isn't on the GPU
/// yet, or has its old size there, so an update sends it first.
pub fn current_texture(app: &mut App, entity: Entity) -> Result<Texture> {
    let size = app
        .world()
        .get::<Image>(entity)
        .ok_or(ProcessingError::ImageNotFound)?
        .size;
    let ready = gpu_image(app, entity).is_ok_and(|gpu| gpu.texture_descriptor.size == size);
    if !ready {
        app.update();
    }
    Ok(gpu_image(app, entity)?.texture.clone())
}

pub fn gpu_image(app: &mut App, entity: Entity) -> Result<&GpuImage> {
    let handle = app
        .world()
        .get::<Image>(entity)
        .ok_or(ProcessingError::ImageNotFound)?
        .handle
        .clone();
    let render_world = app.sub_app(RenderApp).world();
    let gpu_images = render_world.resource::<RenderAssets<GpuImage>>();
    let gpu_image = gpu_images
        .get(&handle)
        .ok_or(ProcessingError::ImageNotFound)?;
    Ok(gpu_image)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn srgb_bytes_decode_to_linear() {
        let px =
            bytes_to_pixels(&[200, 100, 50, 128], TextureFormat::Rgba8UnormSrgb, 1, 1, 4).unwrap();
        assert_eq!(Srgba::from(px[0]).to_u8_array(), [200, 100, 50, 128]);
        assert!((px[0].red - 0.5776).abs() < 1e-3);

        let px = bytes_to_pixels(&[200, 100, 50, 128], TextureFormat::Rgba8Unorm, 1, 1, 4).unwrap();
        assert_eq!(px[0].to_u8_array(), [200, 100, 50, 128]);
    }

    #[test]
    fn srgb_bytes_round_trip() {
        let bytes: Vec<u8> = (0..=255u8).flat_map(|v| [v, 255 - v, v, v]).collect();
        for format in [TextureFormat::Rgba8Unorm, TextureFormat::Rgba8UnormSrgb] {
            let px = bytes_to_pixels(&bytes, format, 256, 1, 1024).unwrap();
            assert_eq!(pixels_to_bytes(&px, format).unwrap(), bytes);
        }
    }

    #[test]
    fn resizing_scales_the_picture() {
        let (red, blue) = (LinearRgba::RED, LinearRgba::BLUE);
        let row = [red, red, blue, blue];
        assert_eq!(resample(&row, (4, 1), (2, 1)), [red, blue]);
        assert_eq!(resample(&row, (4, 1), (4, 1)), row);
        let big = resample(&row, (4, 1), (16, 3));
        assert_eq!(big.len(), 48);
        assert_eq!((big[0], big[47]), (red, blue));
        // a see-through neighbor doesn't change the color
        let half = resample(&[red, LinearRgba::NONE], (2, 1), (1, 1))[0];
        assert!((half.red - 1.0).abs() < 1e-3 && (half.alpha - 0.5).abs() < 1e-3);
    }

    #[test]
    fn a_missing_side_keeps_the_proportions() {
        let size = |width, height| Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        };
        assert_eq!(fit_size(size(200, 100), size(50, 0)), size(50, 25));
        assert_eq!(fit_size(size(200, 100), size(0, 50)), size(100, 50));
        assert_eq!(fit_size(size(200, 100), size(30, 40)), size(30, 40));
    }

    #[test]
    fn row_padding_is_dropped() {
        let padded = [1, 2, 0, 0, 3, 4, 0, 0];
        assert_eq!(strip_row_padding(&padded, 2, 4), [1, 2, 3, 4]);
        assert_eq!(strip_row_padding(&padded, 4, 4), padded);
    }

    #[test]
    fn region_lands_in_place() {
        let mut dst = vec![0u8; 12];
        copy_region(&mut dst, 4, 1, 1, &[1, 2, 3, 4], 2);
        assert_eq!(dst, [0, 0, 0, 0, 0, 1, 2, 0, 0, 3, 4, 0]);
    }
}
