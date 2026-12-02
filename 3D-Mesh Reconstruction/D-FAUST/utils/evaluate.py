import numpy as np
import trimesh
from scipy.spatial import cKDTree
import utils.general as utils


def _load_mesh(path_or_mesh):
    if isinstance(path_or_mesh, trimesh.Trimesh):
        return path_or_mesh
    return utils.as_mesh(trimesh.load(path_or_mesh))


def _sample_points_with_normals(mesh, num_points, seed=None):
    if seed is not None:
        np.random.seed(seed)
    pnts, face_idx = trimesh.sample.sample_surface(mesh, num_points)
    normals = mesh.face_normals[face_idx]
    return np.asarray(pnts), np.asarray(normals)


def chamfer_distance(pred_mesh, gt_mesh, num_points=30000, seed=0):
    """
    Symmetric Chamfer Distance (squared L2, as commonly reported) between two meshes,
    approximated by sampling `num_points` on each surface.

    Returns dict with:
        cd            : mean(pred->gt) + mean(gt->pred)   (symmetric, standard CD)
        cd_pred_to_gt : one-directional term
        cd_gt_to_pred : one-directional term
    """
    pred_mesh = _load_mesh(pred_mesh)
    gt_mesh = _load_mesh(gt_mesh)

    pred_pnts, _ = _sample_points_with_normals(pred_mesh, num_points, seed=seed)
    gt_pnts, _ = _sample_points_with_normals(gt_mesh, num_points, seed=seed + 1)

    pred_tree = cKDTree(pred_pnts)
    gt_tree = cKDTree(gt_pnts)

    d_pred_to_gt, _ = gt_tree.query(pred_pnts)   # for each pred point, dist to nearest gt point
    d_gt_to_pred, _ = pred_tree.query(gt_pnts)   # for each gt point, dist to nearest pred point

    cd_pred_to_gt = np.mean(d_pred_to_gt ** 2)
    cd_gt_to_pred = np.mean(d_gt_to_pred ** 2)

    return {
        'cd': cd_pred_to_gt + cd_gt_to_pred,
        'cd_pred_to_gt': cd_pred_to_gt,
        'cd_gt_to_pred': cd_gt_to_pred,
    }
    
def hausdorff_distance(pred_mesh, gt_mesh, num_points=30000, seed=0):
    """
    Symmetric Hausdorff Distance between two meshes approximated by sampling
    `num_points` points on each surface.

    Returns dict with:
        hd            : symmetric Hausdorff Distance
        hd_pred_to_gt : one-directional Hausdorff
        hd_gt_to_pred : one-directional Hausdorff
        hd_p95        : symmetric 95th-percentile Hausdorff
    """

    pred_mesh = _load_mesh(pred_mesh)
    gt_mesh = _load_mesh(gt_mesh)

    pred_pnts, _ = _sample_points_with_normals(
        pred_mesh,
        num_points,
        seed=seed
    )

    gt_pnts, _ = _sample_points_with_normals(
        gt_mesh,
        num_points,
        seed=seed + 1
    )

    pred_tree = cKDTree(pred_pnts)
    gt_tree = cKDTree(gt_pnts)

    d_pred_to_gt, _ = gt_tree.query(pred_pnts)
    d_gt_to_pred, _ = pred_tree.query(gt_pnts)

    hd_pred_to_gt = np.max(d_pred_to_gt)
    hd_gt_to_pred = np.max(d_gt_to_pred)

    hd = max(
        hd_pred_to_gt,
        hd_gt_to_pred
    )

    hd_p95 = max(
        np.percentile(d_pred_to_gt, 95),
        np.percentile(d_gt_to_pred, 95)
    )

    return {
        'hd': hd,
        'hd_pred_to_gt': hd_pred_to_gt,
        'hd_gt_to_pred': hd_gt_to_pred,
        'hd_p95': hd_p95,
    }    


def point_to_mesh_distance(pred_mesh, gt_mesh, num_points=30000, seed=0):
    """
    Exact point-to-mesh distance: sample points on the predicted mesh, measure the exact
    (not point-approximated) distance to the closest point on the ground-truth mesh's
    triangles via trimesh's proximity query. This is stricter/more accurate than Chamfer,
    which only compares against a finite point sample of the GT surface.

    Returns dict with:
        p2m            : mean(pred->gt_surface) + mean(gt->pred_surface)
        p2m_pred_to_gt : distance from sampled pred points to the exact GT surface
        p2m_gt_to_pred : distance from sampled gt points to the exact predicted surface
    """
    pred_mesh = _load_mesh(pred_mesh)
    gt_mesh = _load_mesh(gt_mesh)

    pred_pnts, _ = _sample_points_with_normals(pred_mesh, num_points, seed=seed)
    gt_pnts, _ = _sample_points_with_normals(gt_mesh, num_points, seed=seed + 1)

    # trimesh's nearest.on_surface returns (closest_points, distances, triangle_id)
    _, d_pred_to_gt, _ = gt_mesh.nearest.on_surface(pred_pnts)
    _, d_gt_to_pred, _ = pred_mesh.nearest.on_surface(gt_pnts)

    p2m_pred_to_gt = np.mean(d_pred_to_gt)
    p2m_gt_to_pred = np.mean(d_gt_to_pred)

    return {
        'p2m': p2m_pred_to_gt + p2m_gt_to_pred,
        'p2m_pred_to_gt': p2m_pred_to_gt,
        'p2m_gt_to_pred': p2m_gt_to_pred,
    }


def normal_consistency(pred_mesh, gt_mesh, num_points=30000, seed=0):
    """
    Normal consistency: for points sampled on the predicted mesh, find the nearest
    triangle on the ground-truth mesh and compare face normals via absolute cosine
    similarity (absolute value used since global orientation of the predicted implicit
    surface is not guaranteed to match the GT convention). Averaged symmetrically
    (pred->gt and gt->pred).

    Returns dict with:
        normal_consistency            : mean of both directions, in [0, 1], 1 = perfect match
        normal_consistency_pred_to_gt
        normal_consistency_gt_to_pred
    """
    pred_mesh = _load_mesh(pred_mesh)
    gt_mesh = _load_mesh(gt_mesh)

    pred_pnts, pred_normals = _sample_points_with_normals(pred_mesh, num_points, seed=seed)
    gt_pnts, gt_normals = _sample_points_with_normals(gt_mesh, num_points, seed=seed + 1)

    _, _, tri_id_pred_to_gt = gt_mesh.nearest.on_surface(pred_pnts)
    _, _, tri_id_gt_to_pred = pred_mesh.nearest.on_surface(gt_pnts)

    matched_gt_normals = gt_mesh.face_normals[tri_id_pred_to_gt]
    matched_pred_normals = pred_mesh.face_normals[tri_id_gt_to_pred]

    cos_pred_to_gt = np.abs(np.sum(pred_normals * matched_gt_normals, axis=1))
    cos_gt_to_pred = np.abs(np.sum(gt_normals * matched_pred_normals, axis=1))

    nc_pred_to_gt = float(np.mean(cos_pred_to_gt))
    nc_gt_to_pred = float(np.mean(cos_gt_to_pred))

    return {
        'normal_consistency': 0.5 * (nc_pred_to_gt + nc_gt_to_pred),
        'normal_consistency_pred_to_gt': nc_pred_to_gt,
        'normal_consistency_gt_to_pred': nc_gt_to_pred,
    }


def evaluate_reconstruction(pred_mesh_path, gt_mesh_path, num_points=30000, seed=0, verbose=True):
    """
    Convenience wrapper computing all three metrics at once against the same pair of
    loaded meshes (avoids reloading from disk three times).

    IMPORTANT: pred_mesh_path and gt_mesh_path must be in the SAME coordinate frame.
    If you centered/scaled the ground-truth mesh before training (e.g. as
    preprocess/dfaust.py does), apply the identical transform to the GT mesh here, or
    invert it on the prediction, before calling this function.
    """
    pred_mesh = _load_mesh(pred_mesh_path)
    gt_mesh = _load_mesh(gt_mesh_path)

    results = {}
    results.update(chamfer_distance(pred_mesh, gt_mesh, num_points=num_points, seed=seed))
    results.update(hausdorff_distance(pred_mesh, gt_mesh, num_points=num_points, seed=seed))
    results.update(point_to_mesh_distance(pred_mesh, gt_mesh, num_points=num_points, seed=seed))
    results.update(normal_consistency(pred_mesh, gt_mesh, num_points=num_points, seed=seed))

    if verbose:
        print('Chamfer Distance (CD)        : {0:.6e}'.format(results['cd']))
        print('  pred -> gt                 : {0:.6e}'.format(results['cd_pred_to_gt']))
        print('  gt -> pred                 : {0:.6e}'.format(results['cd_gt_to_pred']))
        print('Hausdorff Distance (HD)      : {0:.6e}'.format(results['hd']))
        print('  pred -> gt                 : {0:.6e}'.format(results['hd_pred_to_gt']))
        print('  gt -> pred                 : {0:.6e}'.format(results['hd_gt_to_pred']))
        print('Hausdorff Distance (HD-P95)  : {0:.6e}'.format(results['hd_p95']))
        print('Point-to-Mesh Distance (P2M) : {0:.6e}'.format(results['p2m']))
        print('  pred -> gt surface         : {0:.6e}'.format(results['p2m_pred_to_gt']))
        print('  gt -> pred surface         : {0:.6e}'.format(results['p2m_gt_to_pred']))
        print('Normal Consistency (NC)      : {0:.6e}'.format(results['normal_consistency']))
        print('  pred -> gt                 : {0:.6e}'.format(results['normal_consistency_pred_to_gt']))
        print('  gt -> pred                 : {0:.6e}'.format(results['normal_consistency_gt_to_pred']))

    return results
