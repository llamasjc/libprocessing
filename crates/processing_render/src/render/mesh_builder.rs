use bevy::{
    mesh::{Indices, VertexAttributeValues},
    prelude::*,
};
use lyon::tessellation::{
    FillVertex, StrokeVertex, VertexId,
    geometry_builder::{
        FillGeometryBuilder, GeometryBuilder, GeometryBuilderError, StrokeGeometryBuilder,
    },
};

pub struct MeshBuilder<'a> {
    mesh: &'a mut Mesh,
    color: Color,
    begin_vertex_count: usize,
    begin_index_count: usize,
}

impl<'a> MeshBuilder<'a> {
    pub fn new(mesh: &'a mut Mesh, color: Color) -> Self {
        Self {
            mesh,
            color,
            begin_vertex_count: 0,
            begin_index_count: 0,
        }
    }

    fn push_vertex(&mut self, position: [f32; 3]) -> VertexId {
        let id = VertexId::from_usize(self.vertex_count());

        if let Some(VertexAttributeValues::Float32x3(positions)) =
            self.mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
        {
            positions.push(position);
        }

        if let Some(VertexAttributeValues::Float32x4(colors)) =
            self.mesh.attribute_mut(Mesh::ATTRIBUTE_COLOR)
        {
            colors.push(self.color.to_linear().to_f32_array());
        }

        if let Some(VertexAttributeValues::Float32x3(normals)) =
            self.mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
        {
            normals.push([0.0, 0.0, 1.0]); // flat normal for 2d
        }

        if let Some(VertexAttributeValues::Float32x2(uvs)) =
            self.mesh.attribute_mut(Mesh::ATTRIBUTE_UV_0)
        {
            uvs.push([0.0, 0.0]);
        }

        id
    }

    fn push_index(&mut self, index: u32) {
        if let Some(Indices::U32(indices)) = self.mesh.indices_mut() {
            indices.push(index);
        }
    }

    fn vertex_count(&self) -> usize {
        if let Some(VertexAttributeValues::Float32x3(positions)) =
            self.mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        {
            positions.len()
        } else {
            0
        }
    }
}

impl<'a> GeometryBuilder for MeshBuilder<'a> {
    fn begin_geometry(&mut self) {
        self.begin_vertex_count = self.vertex_count();
        self.begin_index_count = self.mesh.indices().map_or(0, |i| i.len());
    }

    fn add_triangle(&mut self, a: VertexId, b: VertexId, c: VertexId) {
        self.push_index(a.to_usize() as u32);
        self.push_index(b.to_usize() as u32);
        self.push_index(c.to_usize() as u32);
    }

    fn abort_geometry(&mut self) {
        // the tessellator gave up (a NaN coordinate, say): the mesh goes back to what it was
        let count = self.begin_vertex_count;
        for (_, values) in self.mesh.attributes_mut() {
            match values {
                VertexAttributeValues::Float32x2(v) => v.truncate(count),
                VertexAttributeValues::Float32x3(v) => v.truncate(count),
                VertexAttributeValues::Float32x4(v) => v.truncate(count),
                _ => {}
            }
        }
        if let Some(Indices::U32(indices)) = self.mesh.indices_mut() {
            indices.truncate(self.begin_index_count);
        }
    }
}

impl<'a> FillGeometryBuilder for MeshBuilder<'a> {
    fn add_fill_vertex(&mut self, vertex: FillVertex) -> Result<VertexId, GeometryBuilderError> {
        let pos = vertex.position();
        let position = [pos.x, pos.y, 0.0];
        Ok(self.push_vertex(position))
    }
}

impl<'a> StrokeGeometryBuilder for MeshBuilder<'a> {
    fn add_stroke_vertex(
        &mut self,
        vertex: StrokeVertex,
    ) -> Result<VertexId, GeometryBuilderError> {
        let pos = vertex.position();
        let position = [pos.x, pos.y, 0.0];
        Ok(self.push_vertex(position))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::render::primitive::empty_mesh;

    #[test]
    fn a_shape_given_up_on_leaves_no_trace() {
        let mut mesh = empty_mesh();
        let size = |mesh: &Mesh| (mesh.count_vertices(), mesh.indices().unwrap().len());
        for (give_up, expected) in [(false, (3, 3)), (true, (3, 3)), (false, (6, 6))] {
            let mut builder = MeshBuilder::new(&mut mesh, Color::WHITE);
            builder.begin_geometry();
            let [a, b, c] = [0.0, 1.0, 2.0].map(|x| builder.push_vertex([x, x * x, 0.0]));
            builder.add_triangle(a, b, c);
            if give_up {
                builder.abort_geometry();
            }
            assert_eq!(size(&mesh), expected);
        }
    }
}
