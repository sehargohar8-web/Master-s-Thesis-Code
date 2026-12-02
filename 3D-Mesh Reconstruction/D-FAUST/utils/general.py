import os

import numpy as np
import torch
import trimesh


def mkdir_ifnotexists(directory):
    if not os.path.exists(directory):
        os.mkdir(directory)


def as_mesh(scene_or_mesh):
    """
    Convert a possible scene to a mesh.

    If conversion occurs, the returned mesh has only vertex and face data.
    """
    if isinstance(scene_or_mesh, trimesh.Scene):
        if len(scene_or_mesh.geometry) == 0:
            mesh = None  # empty scene
        else:
            # we lose texture information here
            mesh = trimesh.util.concatenate(
                tuple(trimesh.Trimesh(vertices=g.vertices, faces=g.faces)
                    for g in scene_or_mesh.geometry.values()))
    else:
        assert(isinstance(scene_or_mesh, trimesh.Trimesh))
        mesh = scene_or_mesh
    return mesh


def concat_home_dir(path):
    return os.path.join(os.environ['HOME'],'data',path)


def get_class(kls):
    parts = kls.split('.')
    module = ".".join(parts[:-1])
    m = __import__(module)
    for comp in parts[1:]:
        m = getattr(m, comp)
    return m

def to_cuda(torch_obj):
    if torch.cuda.is_available():
        return torch_obj.cuda()
    else:
        return torch_obj


def sample_surface_poisson_disk(mesh, count, seed=None):
    """
    Approximately evenly-spaced ("Poisson-disk"/blue-noise) surface sampling via
    trimesh's rejection-sampling implementation (sample_surface_even). Since rejection
    sampling can return fewer than `count` points, any shortfall is topped up with
    plain uniform sample_surface points so the caller always gets exactly `count`
    points back (the top-up points are uniform-random, not blue-noise, but are a small
    minority when count is reasonable relative to mesh resolution).
    """
    pnts, face_idx = trimesh.sample.sample_surface_even(mesh, count, seed=seed)
    if len(pnts) < count:
        deficit = count - len(pnts)
        print('poisson_disk sampling returned {0}/{1} points (rejection sampling shortfall); '
              'topping up {2} points with uniform sampling'.format(len(pnts), count, deficit))
        extra_pnts, extra_idx = trimesh.sample.sample_surface(mesh, deficit)
        pnts = np.vstack([pnts, extra_pnts])
        face_idx = np.concatenate([face_idx, extra_idx])
    return pnts, face_idx


def load_point_cloud_by_file_extension(file_name, pc_load_type='vertices', num_samples=250000):
    """
    Load a point cloud from disk. Behaviour depends on the file extension and,
    for mesh files, on `pc_load_type`:

      - npy / npz            : loaded as-is (already a point cloud, optionally with normals
                                as extra columns). This is also the recommended path if you
                                pre-generated the raw point cloud with
                                reconstruction/prepare_pointcloud.py.
      - mesh file, 'vertices': use the mesh's own vertices as the point cloud (fast, no
                                normals unless the mesh stores them; only sensible when the
                                mesh vertices are already a dense, roughly-uniform sampling
                                of the surface, e.g. a raw scan / MVS reconstruction).
      - mesh file,
        'sample_surface'     : draw `num_samples` points uniformly at random (area-weighted)
                                over the mesh surface with face normals. Simple and fast, but
                                can cluster/leave gaps since it's not spatially decorrelated.
      - mesh file,
        'poisson_disk'       : draw `num_samples` points approximately evenly spaced
                                (blue-noise / Poisson-disk-like) over the mesh surface, via
                                rejection sampling, with face normals. Recommended default
                                for building a raw point cloud that IGR trains from: even
                                coverage of the geometry matters more than raw speed here,
                                since every epoch only sees a random subset (`points_batch`)
                                of this raw cloud, and gaps in raw coverage become permanent
                                gaps the network never learns.

    Returns a torch.FloatTensor of shape (N, 3) if no normals are available, or (N, 6)
    ([xyz, normal]) if normals were sampled/available.
    """

    ext = file_name.split('.')[-1]

    if ext == "npz" or ext == "npy":
        point_set = torch.tensor(np.load(file_name)).float()
        return point_set

    mesh = as_mesh(trimesh.load(file_name, ext))

    if pc_load_type == 'vertices':
        verts = np.asarray(mesh.vertices)
        try:
            normals = np.asarray(mesh.vertex_normals)
            point_set = np.hstack([verts, normals])
        except Exception:
            point_set = verts

    elif pc_load_type == 'sample_surface':
        pnts, face_idx = trimesh.sample.sample_surface(mesh, num_samples)
        normals = mesh.face_normals[face_idx]
        point_set = np.hstack([pnts, normals])

    elif pc_load_type == 'poisson_disk':
        pnts, face_idx = sample_surface_poisson_disk(mesh, num_samples)
        normals = mesh.face_normals[face_idx]
        point_set = np.hstack([pnts, normals])

    else:
        raise ValueError("unknown pc_load_type '{0}', expected 'vertices', 'sample_surface', "
                          "or 'poisson_disk'".format(pc_load_type))

    return torch.tensor(point_set).float()


class LearningRateSchedule:
    def get_learning_rate(self, epoch):
        pass


class StepLearningRateSchedule(LearningRateSchedule):
    def __init__(self, initial, interval, factor):
        self.initial = initial
        self.interval = interval
        self.factor = factor

    def get_learning_rate(self, epoch):
        return np.maximum(self.initial * (self.factor ** (epoch // self.interval)), 5.0e-6)