from dataclasses import dataclass


@dataclass(frozen=True)
class PlaneLayout:
    pre_layers: int
    core_layers: int
    post_layers: int
    stages: int
    post_planes: int

    @property
    def logical_layers(self) -> int:
        return self.pre_layers + self.core_layers * self.stages + self.post_layers * self.post_planes

    def pre_id(self, layer: int) -> int:
        return layer

    def core_id(self, depth: int, layer: int) -> int:
        return self.pre_layers + layer * self.stages + depth

    def post_id(self, plane: int, layer: int) -> int:
        return self.pre_layers + self.core_layers * self.stages + layer * self.post_planes + plane

    def core_virtual_id(self, layer: int, shift: int = 0) -> int:
        return self.logical_layers + layer * self.stages + shift

    def post_virtual_id(self, layer: int) -> int:
        return self.logical_layers + self.core_layers * self.stages + layer
