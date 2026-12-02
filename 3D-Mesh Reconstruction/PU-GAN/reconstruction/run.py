import os
import sys
import time
project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
sys.path.append(project_dir)
os.chdir(project_dir)
from datetime import datetime
from pyhocon import ConfigFactory
import numpy as np
import argparse
import GPUtil
import torch
import trimesh
import utils.general as utils
from model.sample import Sampler
from model.network import gradient
# new addition
#from model.hash_igr import gradient_consistency_loss
from scipy.spatial import cKDTree
from utils.plots import plot_surface, plot_cuts
from utils.logger import CSVLogger


class ReconstructionRunner:

    def run(self):

        print("running")

        self.data = self.data.cuda()
        self.data.requires_grad_()

        if self.eval:

            print("evaluating epoch: {0}".format(self.startepoch))
            my_path = os.path.join(self.cur_exp_dir, 'evaluation', str(self.startepoch))

            utils.mkdir_ifnotexists(os.path.join(self.cur_exp_dir, 'evaluation'))
            utils.mkdir_ifnotexists(my_path)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            inference_start_time = time.perf_counter()

            self.plot_shapes(epoch=self.startepoch, path=my_path, with_cuts=True)

            if torch.cuda.is_available():
                torch.cuda.synchronize()

            inference_time = time.perf_counter() - inference_start_time

            print("Inference time: {:.2f} seconds".format(inference_time))
            print("Inference time: {:.2f} minutes".format(inference_time / 60.0))

            return

        print("training")
        
        # Training time and GPU memory measurement
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

        training_start_time = time.perf_counter()

        for epoch in range(self.startepoch, self.nepochs + 1):
            
            epoch_start_time = time.perf_counter()

            indices = torch.tensor(np.random.choice(self.data.shape[0], self.points_batch, False))

            cur_data = self.data[indices]

            mnfld_pnts = cur_data[:, :self.d_in]
            mnfld_sigma = self.local_sigma[indices]

            if epoch % self.conf.get_int('train.checkpoint_frequency') == 0:
                print('saving checkpoint: ', epoch)
                self.save_checkpoints(epoch)
                print('plot validation epoch: ', epoch)
                self.plot_shapes(epoch)

            # change back to train mode
            self.network.train()
            self.adjust_learning_rate(epoch)

            nonmnfld_pnts = self.sampler.get_points(mnfld_pnts.unsqueeze(0), mnfld_sigma.unsqueeze(0)).squeeze()

            # forward pass

            mnfld_pred = self.network(mnfld_pnts)
            nonmnfld_pred = self.network(nonmnfld_pnts)

            # compute grad

            mnfld_grad = gradient(mnfld_pnts, mnfld_pred)
            nonmnfld_grad = gradient(nonmnfld_pnts, nonmnfld_pred)

            # manifold loss

            mnfld_loss = (mnfld_pred.abs()).mean()

            # eikonal loss

            grad_loss = ((nonmnfld_grad.norm(2, dim=-1) - 1) ** 2).mean()
            
            # New addition
            #grad_consistency_loss = gradient_consistency_loss(model=self.network,points=mnfld_pnts,sigma=self.grad_sigma)

            # total loss

            loss = (mnfld_loss + self.grad_lambda * grad_loss)
            
            # Change to
            #loss = (mnfld_loss + self.grad_lambda * grad_loss + self.grad_consistency_lambda * grad_consistency_loss)

            # normals loss

            if self.with_normals:
                normals = cur_data[:, -self.d_in:]
                normals_loss = ((mnfld_grad - normals).abs()).norm(2, dim=1).mean()
                loss = loss + self.normals_lambda * normals_loss
            else:
                normals_loss = torch.zeros(1)

            # back propagation

            self.optimizer.zero_grad()

            loss.backward()

            self.optimizer.step()
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()

            epoch_time = time.perf_counter() - epoch_start_time

            if epoch % self.conf.get_int('train.status_frequency') == 0:
                print()  # end the live progress line cleanly before printing the detailed line
                #change print
                print(
                    'Train Epoch: [{}/{} ({:.0f}%)]\tTrain Loss: {:.6f}'
                    '\tManifold loss: {:.6f}\tGrad loss: {:.6f}'
                    '\tNormals Loss: {:.6f}'.format(
                        epoch,
                        self.nepochs,
                        100. * epoch / self.nepochs,
                        loss.item(),
                        mnfld_loss.item(),
                        grad_loss.item(),
                        normals_loss.item()
                    )
             )

                self.loss_logger.log({
                    'epoch': epoch,
                    'loss': loss.item(),
                    'mnfld_loss': mnfld_loss.item(),
                    'grad_loss': grad_loss.item(),
                    'normals_loss': normals_loss.item(),
                    'lr': self.optimizer.param_groups[0]['lr'],
                    'epoch_time_sec': epoch_time,
                })
            elif epoch % self.progress_frequency == 0:
                # lightweight live heartbeat so it's visible training is progressing between
                # the (less frequent) detailed status/logging lines above
                sys.stdout.write('\rEpoch {0}/{1}  loss={2:.6f}'.format(
                    epoch, self.nepochs, loss.item()).ljust(80))
                sys.stdout.flush()

        print()
        
        # Training time and GPU memory measurement
        training_end_time = time.perf_counter()
        total_training_time = training_end_time - training_start_time

        if torch.cuda.is_available():
            peak_gpu_memory = torch.cuda.max_memory_allocated() / (1024 ** 3)
        else:
            peak_gpu_memory = 0.0

        print("=" * 70)
        print("Training time: {:.2f} seconds".format(total_training_time))
        print("Training time: {:.2f} minutes".format(total_training_time / 60.0))
        print("Peak GPU memory allocated: {:.2f} GB".format(peak_gpu_memory))
        print("=" * 70)
        self.loss_logger.close()
        try:
            from utils.logger import plot_loss_curve
            plot_loss_curve(self.loss_csv_path)
        except Exception as e:
            print('could not plot loss curve: {0}'.format(e))

    def plot_shapes(self, epoch, path=None, with_cuts=False):
        # plot network validation shapes
        with torch.no_grad():

            self.network.eval()

            if not path:
                path = self.plots_dir

            indices = torch.tensor(np.random.choice(self.data.shape[0], self.points_batch, False))

            pnts = self.data[indices, :3]

            plot_surface(with_points=True,
                         points=pnts,
                         decoder=self.network,
                         path=path,
                         epoch=epoch,
                         shapename=self.expname,
                         **self.conf.get_config('plot'))

            if with_cuts:
                plot_cuts(points=pnts,
                          decoder=self.network,
                          path=path,
                          epoch=epoch,
                          near_zero=False)

    def __init__(self, **kwargs):

        # anchored to __file__ (set once at module load, before any chdir), not to a second
        # os.pardir hop off the current working directory -- that assumption silently breaks
        # if reconstruction/run.py isn't nested exactly two levels under the project root
        # (e.g. project/code/reconstruction/run.py vs. project/reconstruction/run.py), sending
        # exps/ to the wrong place with no error.
        self.home_dir = project_dir

        # config setting

        if type(kwargs['conf']) == str:
            self.conf_filename = './reconstruction/' + kwargs['conf']
            self.conf = ConfigFactory.parse_file(self.conf_filename)
        else:
            self.conf = kwargs['conf']

        self.expname = kwargs['expname']

        # GPU settings

        self.GPU_INDEX = kwargs['gpu_index']

        if not self.GPU_INDEX == 'ignore':
            os.environ["CUDA_VISIBLE_DEVICES"] = '{0}'.format(self.GPU_INDEX)

        self.num_of_gpus = torch.cuda.device_count()

        self.eval = kwargs['eval']

        # settings for loading an existing experiment

        if (kwargs['is_continue'] or self.eval) and kwargs['timestamp'] == 'latest':
            if os.path.exists(os.path.join(self.home_dir, 'exps', self.expname)):
                timestamps = [
                    d for d in os.listdir(os.path.join(self.home_dir, 'exps', self.expname))
                    if os.path.isdir(os.path.join(self.home_dir, 'exps', self.expname, d))
                    and d[0].isdigit()
                    ]
                if (len(timestamps)) == 0:
                    is_continue = False
                    timestamp = None
                else:
                    timestamp = sorted(timestamps)[-1]
                    is_continue = True
            else:
                is_continue = False
                timestamp = None
        else:
            timestamp = kwargs['timestamp']
            is_continue = kwargs['is_continue'] or self.eval

        self.exps_folder_name = 'exps'

        utils.mkdir_ifnotexists(utils.concat_home_dir(os.path.join(self.home_dir, self.exps_folder_name)))

        self.expdir = utils.concat_home_dir(os.path.join(self.home_dir, self.exps_folder_name, self.expname))
        utils.mkdir_ifnotexists(self.expdir)

        # --- true model input: persisted once, reused by every subsequent run/eval ---
        # Without this, pc_load_type='sample_surface'/'poisson_disk' would draw a FRESH random
        # point cloud from the mesh every time run.py (or evaluate.py) is launched -- meaning
        # --eval, --is_continue, and any later inspection would silently see DIFFERENT points
        # than what training actually started with. Instead: sample once, save to
        # exps/<expname>/input_pc/, and every later invocation loads that exact saved file.
        self.input_pc_dir = os.path.join(self.expdir, 'input_pc')
        utils.mkdir_ifnotexists(self.input_pc_dir)
        self.input_pc_path = os.path.join(self.input_pc_dir, self.expname + '.npy')

        self.input_file = self.conf.get_string('train.input_path')
        self.pc_load_type = self.conf.get_string('train.pc_load_type', default='vertices')
        self.num_samples = self.conf.get_int('train.num_samples', default=250000)
        resample_input_pc = kwargs.get('resample_input_pc', False)

        if os.path.isfile(self.input_pc_path) and not resample_input_pc:
            print('reusing existing input point cloud (the true, fixed model input for this '
                  'experiment): {0}'.format(self.input_pc_path))
            print('(pass --resample_input_pc to force re-sampling from train.input_path instead)')
            self.data = utils.load_point_cloud_by_file_extension(self.input_pc_path)
        else:
            self.data = utils.load_point_cloud_by_file_extension(self.input_file,
                                                                  pc_load_type=self.pc_load_type,
                                                                  num_samples=self.num_samples)
            np.save(self.input_pc_path, self.data.numpy())
            try:
                input_pc_ply_path = os.path.join(self.input_pc_dir, self.expname + '_input_pc.ply')
                trimesh.points.PointCloud(self.data[:, :3].numpy()).export(input_pc_ply_path)
            except Exception as e:
                input_pc_ply_path = None
                print('could not export input_pc visualization ply: {0}'.format(e))
            print('saved true model input point cloud ({0} points, sampled via pc_load_type={1}) to:'.format(
                self.data.shape[0], self.pc_load_type))
            print('  {0}'.format(self.input_pc_path))
            if input_pc_ply_path is not None:
                print('  {0}  (for visualization)'.format(input_pc_ply_path))

        points_batch = kwargs['points_batch']
        if self.data.shape[0] < points_batch:
            raise ValueError(
                "Loaded point cloud has only {0} points, but --points_batch is {1}. "
                "Either: (a) set train.pc_load_type = poisson_disk (or sample_surface) with "
                "train.num_samples >= {1} in your conf (recommended for low-poly/CAD-like meshes) "
                "and pass --resample_input_pc, or (b) pass --points_batch <= {0} on the command line.".format(
                    self.data.shape[0], points_batch))

        batch_ratio = points_batch / self.data.shape[0]
        if batch_ratio > 0.5:
            print("WARNING: points_batch ({0}) is {1:.0%} of the raw point cloud size ({2}). "
                  "Each epoch's batch should be a *partial* random view of the geometry so "
                  "different epochs see different subsets; with a raw cloud this small "
                  "relative to the batch, epochs are nearly identical and local_sigma "
                  "(kNN-based) estimates get noisier. Consider a denser raw point cloud "
                  "(e.g. regenerate with reconstruction/prepare_pointcloud.py --num_points 50000, "
                  "then pass --resample_input_pc) or a smaller --points_batch (8192-16384 is typical).".format(
                      points_batch, batch_ratio, self.data.shape[0]))


        sigma_set = []
        ptree = cKDTree(self.data)

        for p in np.array_split(self.data, 100, axis=0):
            d = ptree.query(p, 50 + 1)
            sigma_set.append(d[0][:, -1])

        sigmas = np.concatenate(sigma_set)
        self.local_sigma = torch.from_numpy(sigmas).float().cuda()

        if is_continue:
            self.timestamp = timestamp
        else:
            self.timestamp = '{:%Y_%m_%d_%H_%M_%S}'.format(datetime.now())

        self.cur_exp_dir = os.path.join(self.expdir, self.timestamp)
        utils.mkdir_ifnotexists(self.cur_exp_dir)

        print('=' * 70)
        print('training outputs will be saved to: {0}'.format(os.path.abspath(self.cur_exp_dir)))
        print('=' * 70)

        self.plots_dir = os.path.join(self.cur_exp_dir, 'plots')
        utils.mkdir_ifnotexists(self.plots_dir)

        self.loss_csv_path = os.path.join(self.cur_exp_dir, 'loss_log.csv')
        self.loss_logger = CSVLogger(self.loss_csv_path,
                                      fieldnames=['epoch', 'loss', 'mnfld_loss', 'grad_loss', 'normals_loss', 'epoch_time_sec' , 'lr'])

        self.checkpoints_path = os.path.join(self.cur_exp_dir, 'checkpoints')
        utils.mkdir_ifnotexists(self.checkpoints_path)

        self.checkpoints_path = os.path.join(self.cur_exp_dir, 'checkpoints')
        utils.mkdir_ifnotexists(self.checkpoints_path)

        self.model_params_subdir = "ModelParameters"
        self.optimizer_params_subdir = "OptimizerParameters"

        utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.model_params_subdir))
        utils.mkdir_ifnotexists(os.path.join(self.checkpoints_path, self.optimizer_params_subdir))

        self.nepochs = kwargs['nepochs']

        self.points_batch = kwargs['points_batch']
        self.progress_frequency = kwargs.get('progress_frequency', 1)

        self.global_sigma = self.conf.get_float('network.sampler.properties.global_sigma')
        self.sampler = Sampler.get_sampler(self.conf.get_string('network.sampler.sampler_type'))(self.global_sigma,
                                                                                                 self.local_sigma)
        self.grad_lambda = self.conf.get_float('network.loss.lambda')
        self.normals_lambda = self.conf.get_float('network.loss.normals_lambda')
        
        # new addition
        #self.grad_consistency_lambda = self.conf.get_float('network.loss.grad_consistency_lambda',default=0.01)
        #self.grad_sigma = self.conf.get_float('network.loss.grad_sigma',default=0.005)
        
        # use normals if data has  normals and normals_lambda is positive
        self.with_normals = self.normals_lambda > 0 and self.data.shape[-1] >= 6

        self.d_in = self.conf.get_int('train.d_in')

        self.network = utils.get_class(self.conf.get_string('train.network_class'))(d_in=self.d_in,
                                                                                    **self.conf.get_config(
                                                                                        'network.inputs'))

        if torch.cuda.is_available():
            self.network.cuda()

        self.lr_schedules = self.get_learning_rate_schedules(self.conf.get_list('train.learning_rate_schedule'))
        self.weight_decay = self.conf.get_float('train.weight_decay')

        self.startepoch = 0

        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": self.network.parameters(),
                    "lr": self.lr_schedules[0].get_learning_rate(0),
                    "weight_decay": self.weight_decay
                },
            ])

        # if continue load checkpoints

        if is_continue:
            old_checkpnts_dir = os.path.join(self.expdir, timestamp, 'checkpoints')

            saved_model_state = torch.load(
                os.path.join(old_checkpnts_dir, 'ModelParameters', str(kwargs['checkpoint']) + ".pth"),weights_only=False)
            self.network.load_state_dict(saved_model_state["model_state_dict"])

            data = torch.load(
                os.path.join(old_checkpnts_dir, 'OptimizerParameters', str(kwargs['checkpoint']) + ".pth"),weights_only=False)
            self.optimizer.load_state_dict(data["optimizer_state_dict"])
            self.startepoch = saved_model_state['epoch']

    def get_learning_rate_schedules(self, schedule_specs):

        schedules = []

        for schedule_specs in schedule_specs:

            if schedule_specs["Type"] == "Step":
                schedules.append(
                    utils.StepLearningRateSchedule(
                        schedule_specs["Initial"],
                        schedule_specs["Interval"],
                        schedule_specs["Factor"],
                    )
                )

            else:
                raise Exception(
                    'no known learning rate schedule of type "{}"'.format(
                        schedule_specs["Type"]
                    )
                )

        return schedules

    def adjust_learning_rate(self, epoch):
        for i, param_group in enumerate(self.optimizer.param_groups):
            param_group["lr"] = self.lr_schedules[i].get_learning_rate(epoch)

    def save_checkpoints(self, epoch):

        torch.save(
            {"epoch": epoch, "model_state_dict": self.network.state_dict()},
            os.path.join(self.checkpoints_path, self.model_params_subdir, str(epoch) + ".pth"))
        torch.save(
            {"epoch": epoch, "model_state_dict": self.network.state_dict()},
            os.path.join(self.checkpoints_path, self.model_params_subdir, "latest.pth"))

        torch.save(
            {"epoch": epoch, "optimizer_state_dict": self.optimizer.state_dict()},
            os.path.join(self.checkpoints_path, self.optimizer_params_subdir, str(epoch) + ".pth"))
        torch.save(
            {"epoch": epoch, "optimizer_state_dict": self.optimizer.state_dict()},
            os.path.join(self.checkpoints_path, self.optimizer_params_subdir, "latest.pth"))


if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--points_batch', type=int, default=16384, help='point batch size')
    parser.add_argument('--nepoch', type=int, default=100000, help='number of epochs to train for')
    parser.add_argument('--progress_frequency', type=int, default=1,
                         help='print a live one-line progress heartbeat (epoch/loss) every N epochs, '
                              'separate from the more detailed --conf train.status_frequency line')
    parser.add_argument('--conf', type=str, default='setup.conf')
    parser.add_argument('--expname', type=str, default='single_shape')
    parser.add_argument('--gpu', type=str, default='2', help='GPU to use [default: GPU auto]')
    parser.add_argument('--is_continue', default=False, action="store_true", help='continue')
    parser.add_argument('--timestamp', default='latest', type=str)
    parser.add_argument('--checkpoint', default='latest', type=str)
    parser.add_argument('--eval', default=False, action="store_true")
    parser.add_argument('--resample_input_pc', default=False, action="store_true",
                         help='force re-sampling the input point cloud from train.input_path instead of '
                              'reusing the existing exps/<expname>/input_pc/<expname>.npy (use this if you '
                              'changed the mesh, pc_load_type, or num_samples for this expname)')

    args = parser.parse_args()

    if args.gpu == "auto":
        deviceIDs = GPUtil.getAvailable(order='memory', limit=1, maxLoad=0.5, maxMemory=0.5, includeNan=False, excludeID=[],
                                    excludeUUID=[])
        gpu = deviceIDs[0]
    else:
        gpu = args.gpu

    trainrunner = ReconstructionRunner(
            conf=args.conf,
            points_batch=args.points_batch,
            nepochs=args.nepoch,
            progress_frequency=args.progress_frequency,
            expname=args.expname,
            gpu_index=gpu,
            is_continue=args.is_continue,
            timestamp=args.timestamp,
            checkpoint=args.checkpoint,
            eval=args.eval,
            resample_input_pc=args.resample_input_pc
    )

    trainrunner.run()
