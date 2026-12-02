import os
import sys
project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.append(project_dir)
os.chdir(project_dir)

import argparse
import json
import numpy as np
import trimesh

import utils.general as utils


def prepare_point_cloud(mesh_path, out_dir, num_points=50000, sampling='poisson_disk',
                         center=False, seed=None, name=None):
    """
    Load `mesh_path`, sample `num_points` points (+ normals) from its surface using
    `sampling` ('poisson_disk' | 'sample_surface' | 'vertices'), and save the result as
    the fixed "raw point cloud" that training will read from — generated once, reused
    for every subsequent training run (reproducible, and avoids re-sampling cost / a
    different random point cloud on every launch).

    Saves, under out_dir/<name>/:
        <name>.npy                  - (N, 6) [xyz, normal] raw point cloud fed to run.py
        <name>_raw_pointcloud.ply   - the same points, as a point-cloud PLY, for
                                       visualization in MeshLab / CloudCompare / Open3D
        <name>_normalization.json   - {"center": [...], "scale": ...} if center=True,
                                       so ground-truth comparisons can be un-normalized later
    """
    if name is None:
        name = os.path.splitext(os.path.basename(mesh_path))[0]

    save_dir = os.path.join(out_dir, name)
    os.makedirs(save_dir, exist_ok=True)

    mesh = utils.as_mesh(trimesh.load(mesh_path))

    if sampling == 'vertices':
        pnts = np.asarray(mesh.vertices)
        normals = np.asarray(mesh.vertex_normals)
    elif sampling == 'sample_surface':
        pnts, face_idx = trimesh.sample.sample_surface(mesh, num_points)
        normals = mesh.face_normals[face_idx]
    elif sampling == 'poisson_disk':
        pnts, face_idx = utils.sample_surface_poisson_disk(mesh, num_points, seed=seed)
        normals = mesh.face_normals[face_idx]
    else:
        raise ValueError("unknown sampling '{0}', expected 'vertices', 'sample_surface', "
                          "or 'poisson_disk'".format(sampling))

    center_vec = np.zeros(3)
    scale = 1.0
    if center:
        center_vec = pnts.mean(axis=0)
        pnts = pnts - center_vec

    point_set = np.hstack([pnts, normals]).astype(np.float32)

    npy_path = os.path.join(save_dir, '{0}.npy'.format(name))
    np.save(npy_path, point_set)

    ply_path = os.path.join(save_dir, '{0}_raw_pointcloud.ply'.format(name))
    trimesh.points.PointCloud(pnts).export(ply_path)

    norm_path = os.path.join(save_dir, '{0}_normalization.json'.format(name))
    with open(norm_path, 'w') as f:
        json.dump({'center': center_vec.tolist(), 'scale': scale}, f, indent=2)

    print('sampling method   : {0}'.format(sampling))
    print('points requested  : {0}'.format(num_points))
    print('points saved      : {0}'.format(point_set.shape[0]))
    print('raw point cloud   : {0}'.format(npy_path))
    print('visualization ply : {0}'.format(ply_path))
    print('normalization     : {0}'.format(norm_path))
    print()
    print('Next step: set train.input_path = {0} in your setup.conf'.format(npy_path))

    return npy_path


if __name__ == '__main__':

    parser = argparse.ArgumentParser(
        description='Sample a fixed raw point cloud from a mesh and save it for reuse across training runs.')
    parser.add_argument('--mesh_path', type=str, required=True, help='path to input mesh (.obj/.ply/.off/...)')
    parser.add_argument('--out_dir', type=str, default='./data/raw_pointclouds', help='output folder')
    parser.add_argument('--num_points', type=int, default=50000,
                         help='number of raw points to sample (recommend >= ~6x points_batch, '
                              'so every training epoch sees a genuinely different partial view '
                              'of the geometry; e.g. 50000 raw points with points_batch=8192-16384)')
    parser.add_argument('--sampling', type=str, default='poisson_disk',
                         choices=['poisson_disk', 'sample_surface', 'vertices'],
                         help='poisson_disk (recommended): even/blue-noise coverage of the surface. '
                              'sample_surface: fast uniform-random. vertices: use mesh vertices as-is.')
    parser.add_argument('--center', action='store_true', help='center the point cloud at the origin')
    parser.add_argument('--seed', type=int, default=None, help='random seed for reproducible sampling')
    parser.add_argument('--name', type=str, default=None, help='output name (default: mesh filename stem)')

    args = parser.parse_args()

    prepare_point_cloud(args.mesh_path, args.out_dir, num_points=args.num_points,
                        sampling=args.sampling, center=args.center, seed=args.seed, name=args.name)