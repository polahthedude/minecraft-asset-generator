from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader
import numpy as np
import pygame
from pygame.locals import *
from src.rendering.texture_mapper import TextureMapper

class OpenGLCube:
    def __init__(self):
        pygame.init()
        self.width, self.height = 800, 600
        self.screen = pygame.display.set_mode((self.width, self.height), DOUBLEBUF | OPENGL)
        self.clock = pygame.time.Clock()
        self.shader_program = self.create_shader_program()
        self.cube_vertices = self.create_cube_vertices()
        self.texture_mapper = TextureMapper()
        self.texture_id = None

    def create_shader_program(self):
        vertex_shader = compileShader(self.load_shader("assets/shaders/vertex.glsl"), GL_VERTEX_SHADER)
        fragment_shader = compileShader(self.load_shader("assets/shaders/fragment.glsl"), GL_FRAGMENT_SHADER)
        return compileProgram(vertex_shader, fragment_shader)

    def load_shader(self, filepath):
        with open(filepath, 'r') as file:
            return file.read()

    def create_cube_vertices(self):
        vertices = np.array([
            -1, -1, -1, 0, 0,
             1, -1, -1, 1, 0,
             1,  1, -1, 1, 1,
            -1,  1, -1, 0, 1,
            -1, -1,  1, 0, 0,
             1, -1,  1, 1, 0,
             1,  1,  1, 1, 1,
            -1,  1,  1, 0, 1,
        ], dtype='float32')

        indices = np.array([
            0, 1, 2, 2, 3, 0,
            4, 5, 6, 6, 7, 4,
            0, 4, 5, 5, 1, 0,
            2, 6, 7, 7, 3, 2,
            1, 2, 6, 6, 5, 1,
            4, 7, 3, 3, 0, 4,
        ], dtype='uint32')

        return vertices, indices

    def load_texture(self, texture_path):
        self.texture_id = self.texture_mapper.load_texture(texture_path)

    def render(self):
        vertices, indices = self.cube_vertices
        vao = glGenVertexArrays(1)
        vbo = glGenBuffers(1)
        ebo = glGenBuffers(1)

        glBindVertexArray(vao)

        glBindBuffer(GL_ARRAY_BUFFER, vbo)
        glBufferData(GL_ARRAY_BUFFER, vertices.nbytes, vertices, GL_STATIC_DRAW)

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo)
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.nbytes, indices, GL_STATIC_DRAW)

        glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 5 * vertices.itemsize, ctypes.c_void_p(0))
        glEnableVertexAttribArray(0)

        glVertexAttribPointer(1, 2, GL_FLOAT, GL_FALSE, 5 * vertices.itemsize, ctypes.c_void_p(3 * vertices.itemsize))
        glEnableVertexAttribArray(1)

        glUseProgram(self.shader_program)
        glEnable(GL_DEPTH_TEST)

        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
            glBindTexture(GL_TEXTURE_2D, self.texture_id)
            glDrawElements(GL_TRIANGLES, 36, GL_UNSIGNED_INT, None)
            pygame.display.flip()
            self.clock.tick(60)

    def cleanup(self):
        pygame.quit()