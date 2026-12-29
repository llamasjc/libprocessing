//! Keeps the last pixels copied from the GPU, so that reading them one at a time doesn't copy the
//! whole image for every pixel.
use bevy::{prelude::*, render::render_resource::TextureFormat};
use processing_core::error::{ProcessingError, Result};

use crate::image::{bytes_to_pixels, copy_region, pixel_size};

/// Pixels of an image or graphics as they were at the last read. Every engine update drops them,
/// and so must anything else that writes to the texture on the GPU (see [`clear`]).
#[derive(Component)]
pub struct PixelCache {
    pub bytes: Vec<u8>,
    pub format: TextureFormat,
    pub width: u32,
    pub height: u32,
}

impl PixelCache {
    pub fn get(&self, x: u32, y: u32) -> Result<LinearRgba> {
        if x >= self.width || y >= self.height {
            return Err(ProcessingError::InvalidArgument(format!(
                "pixel ({x}, {y}) out of bounds for {}x{}",
                self.width, self.height
            )));
        }
        let px_size = pixel_size(self.format)?;
        let start = (y as usize * self.width as usize + x as usize) * px_size;
        let px = &self.bytes[start..start + px_size];
        Ok(bytes_to_pixels(px, self.format, 1, 1, px_size)?[0])
    }

    /// Apply a write that also went to the texture. The region must be inside the image.
    pub fn write(&mut self, x: u32, y: u32, width: u32, px_size: u32, data: &[u8]) {
        let px_size = px_size as usize;
        copy_region(
            &mut self.bytes,
            self.width as usize * px_size,
            x as usize * px_size,
            y as usize,
            data,
            width as usize * px_size,
        );
    }
}

/// Drop every cached copy at the start of an update, which may draw to any texture.
pub fn clear_all(mut commands: Commands, caches: Query<Entity, With<PixelCache>>) {
    for entity in &caches {
        commands.entity(entity).remove::<PixelCache>();
    }
}

/// Drop the cached copy of one image or graphics, after a GPU write outside an update.
pub fn clear(app: &mut App, entity: Entity) {
    if let Ok(mut entity) = app.world_mut().get_entity_mut(entity) {
        entity.remove::<PixelCache>();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cache() -> PixelCache {
        PixelCache {
            bytes: (0..24).collect(),
            format: TextureFormat::Rgba8Unorm,
            width: 3,
            height: 2,
        }
    }

    #[test]
    fn reads_one_pixel() {
        let px = cache().get(1, 1).unwrap();
        assert_eq!(px.to_u8_array(), [16, 17, 18, 19]);
        assert!(cache().get(3, 0).is_err());
        assert!(cache().get(0, 2).is_err());
    }

    #[test]
    fn sees_later_writes() {
        let mut cache = cache();
        cache.write(2, 0, 1, 4, &[9, 8, 7, 6]);
        assert_eq!(cache.get(2, 0).unwrap().to_u8_array(), [9, 8, 7, 6]);
        assert_eq!(cache.get(0, 1).unwrap().to_u8_array(), [12, 13, 14, 15]);
    }

    // set() converts pixels for a canvas with screen values, and back again for the cache
    #[test]
    fn canvas_conversion_round_trips() {
        let format = TextureFormat::Rgba16Float;
        let px = LinearRgba::from(Srgba::rgba_u8(200, 100, 50, 128));
        let mut bytes = crate::image::pixels_to_bytes(&[px], format).unwrap();
        crate::color::convert_canvas_bytes(&mut bytes, format, true);
        crate::color::convert_canvas_bytes(&mut bytes, format, false);
        let back = bytes_to_pixels(&bytes, format, 1, 1, 8).unwrap()[0];
        assert_eq!(Srgba::from(back).to_u8_array(), [200, 100, 50, 128]);
    }

    #[test]
    fn an_update_drops_it() {
        let mut app = App::new();
        app.add_systems(First, clear_all);
        let entity = app.world_mut().spawn(cache()).id();
        app.update();
        assert!(app.world().get::<PixelCache>(entity).is_none());
    }
}
