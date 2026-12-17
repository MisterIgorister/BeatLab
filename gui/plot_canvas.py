"""PlotCanvas: a Matplotlib figure inside a Qt window; used by the main window and the analysis window."""
from matplotlib import pyplot as plt
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure


class PlotCanvas(FigureCanvas):
    """A Matplotlib figure that can be placed inside a Qt window like any other widget."""

    def __init__(self, parent=None):
        """Create the figure with one set of axes (self.axis) and attach it to `parent`."""
        plt.style.use("ggplot")              # grey background with a white grid, for every plot of the program
        self.figure = Figure(figsize=(8, 6))
        self.axis = self.figure.add_subplot(111)    # 1 row, 1 column, first (and only) plot
        super().__init__(self.figure)
        self.setParent(parent)

    def draw_template(self, title="CardioMyoLyser - Cardiomyocyte Contractions", x_label="x-axis", y_label="y-axis",
                      grid=True, linestyle="--"):
        """Put the title, the axis labels and the grid on the (usually freshly cleared) axes."""
        self.axis.set_title(title)
        self.axis.set_xlabel(x_label)
        self.axis.set_ylabel(y_label)
        self.axis.grid(grid, linestyle=linestyle)
