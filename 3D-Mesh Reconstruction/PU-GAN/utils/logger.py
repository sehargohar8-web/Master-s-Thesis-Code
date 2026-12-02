import csv
import os


class CSVLogger:
    """
    Minimal append-only CSV logger for training losses.

    Usage:
        logger = CSVLogger(path_to_csv, fieldnames=['epoch', 'loss', 'mnfld_loss', 'grad_loss', 'normals_loss'])
        logger.log({'epoch': epoch, 'loss': loss.item(), ...})
    """

    def __init__(self, path, fieldnames):
        self.path = path
        self.fieldnames = fieldnames

        write_header = not os.path.exists(self.path)
        self._file = open(self.path, 'a', newline='')
        self._writer = csv.DictWriter(self._file, fieldnames=self.fieldnames)
        if write_header:
            self._writer.writeheader()
            self._file.flush()

    def log(self, row):
        self._writer.writerow(row)
        self._file.flush()

    def close(self):
        self._file.close()


def plot_loss_curve(csv_path, out_path=None, x_field='epoch',
                     y_fields=('loss', 'mnfld_loss', 'grad_loss', 'normals_loss')):
    """
    Read a CSV produced by CSVLogger and save a loss-curve plot.
    Kept separate from training so it has no matplotlib import at train time
    (matplotlib is only needed when actually plotting).
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if out_path is None:
        out_path = os.path.splitext(csv_path)[0] + '.png'

    rows = []
    with open(csv_path, 'r', newline='') as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if len(rows) == 0:
        print('no rows found in {0}, skipping plot'.format(csv_path))
        return

    x = [float(r[x_field]) for r in rows]

    plt.figure(figsize=(8, 5))
    for y_field in y_fields:
        if y_field not in rows[0]:
            continue
        y = [float(r[y_field]) for r in rows]
        plt.plot(x, y, label=y_field)

    plt.xlabel(x_field)
    plt.ylabel('loss')
    plt.yscale('log')
    plt.legend()
    plt.title('training loss')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()
    print('saved loss curve to {0}'.format(out_path))


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument('--csv', type=str, required=True, help='path to loss csv produced during training')
    parser.add_argument('--out', type=str, default=None, help='output png path')
    args = parser.parse_args()

    plot_loss_curve(args.csv, args.out)
