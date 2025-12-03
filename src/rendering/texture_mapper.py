class TextureMapper:
    def __init__(self, cube):
        self.cube = cube

    def map_texture(self, texture):
        # Bind the texture to the cube
        self.cube.bind_texture(texture)

    def update_texture(self, new_texture):
        # Update the cube's texture with a new one
        self.cube.update_texture(new_texture)

    def render(self):
        # Render the cube with the current texture
        self.cube.render()