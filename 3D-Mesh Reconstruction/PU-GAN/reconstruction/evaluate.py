import os
import sys
project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.append(project_dir)
os.chdir(project_dir)

import argparse
import json
from pyhocon import ConfigFactory

import utils.general as utils
from utils.evaluate import evaluate_reconstruction


if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Evaluate an IGR reconstruction against a ground-truth mesh '
                                                  '(Chamfer distance, point-to-mesh distance, normal consistency).')
    parser.add_argument('--expname', type=str, required=True, help='experiment name (as passed to run.py)')
    parser.add_argument('--timestamp', type=str, default='latest', help='experiment timestamp, or "latest"')
    parser.add_argument('--checkpoint', type=str, default='latest', help='checkpoint epoch used for --eval in run.py')
    parser.add_argument('--conf', type=str, default='setup.conf')
    parser.add_argument('--gt_mesh', type=str, default=None,
                         help='path to ground-truth mesh. If omitted, falls back to train.gt_mesh_path in --conf')
    parser.add_argument('--pred_mesh', type=str, default=None,
                         help='path to the predicted .ply. If omitted, it is located automatically under '
                              'exps/<expname>/<timestamp>/evaluation/<checkpoint>/')
    parser.add_argument('--num_points', type=int, default=30000, help='number of points sampled per mesh per metric')
    parser.add_argument('--out', type=str, default=None, help='where to save metrics as json (default: alongside pred mesh)')

    args = parser.parse_args()

    conf_filename = './reconstruction/' + args.conf
    conf = ConfigFactory.parse_file(conf_filename)

    gt_mesh_path = args.gt_mesh or conf.get_string('train.gt_mesh_path', default='')
    if not gt_mesh_path:
        raise ValueError('no ground-truth mesh provided: pass --gt_mesh or set train.gt_mesh_path in {0}'
                          .format(conf_filename))

    # anchored to __file__/project_dir (see top of file), not a second os.pardir hop off cwd --
    # must match how reconstruction/run.py resolves its own exps/ location, or evaluate.py will
    # look in the wrong place for the predicted mesh
    home_dir = project_dir
    expdir = utils.concat_home_dir(os.path.join(home_dir, 'exps', args.expname))

    if args.timestamp == 'latest':
        timestamps = os.listdir(expdir)
        timestamp = sorted(timestamps)[-1]
    else:
        timestamp = args.timestamp

    cur_exp_dir = os.path.join(expdir, timestamp)

    if args.pred_mesh is not None:
        pred_mesh_path = args.pred_mesh
    else:
        eval_dir = os.path.join(cur_exp_dir, 'evaluation', str(args.checkpoint))
        # plot_surface names files 'igr_<epoch>_<shapename>.ply'; shapename == expname here.
        candidate = os.path.join(eval_dir, 'igr_{0}_{1}.ply'.format(args.checkpoint, args.expname))
        if not os.path.isfile(candidate):
            matches = [f for f in os.listdir(eval_dir) if f.endswith('.ply')] if os.path.isdir(eval_dir) else []
            if len(matches) == 0:
                raise FileNotFoundError('could not find a predicted .ply under {0}; pass --pred_mesh explicitly. '
                                         'Did you run `python reconstruction/run.py --eval --checkpoint {1}` first?'
                                         .format(eval_dir, args.checkpoint))
            candidate = os.path.join(eval_dir, matches[0])
        pred_mesh_path = candidate

    print('predicted mesh : {0}'.format(pred_mesh_path))
    print('ground truth   : {0}'.format(gt_mesh_path))

    results = evaluate_reconstruction(pred_mesh_path, gt_mesh_path, num_points=args.num_points)

    out_path = args.out
    if out_path is None:
        out_path = os.path.join(os.path.dirname(pred_mesh_path), 'eval_metrics.json')

    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)
    print('saved metrics to {0}'.format(out_path))