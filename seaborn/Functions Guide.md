'''
# Seaborn – Complete Functions Guide

## 1. Import Seaborn

```python
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
```

## 2. Basic Plotting Functions

```python
sns.lineplot()          # Line plot
sns.scatterplot()       # Scatter plot
sns.barplot()           # Bar chart
sns.countplot()         # Count plot
sns.histplot()          # Histogram
sns.kdeplot()           # Kernel density plot
sns.ecdfplot()          # Empirical cumulative distribution
sns.rugplot()           # Rug plot
sns.stripplot()         # Strip plot
sns.swarmplot()         # Swarm plot
sns.boxplot()           # Box plot
sns.violinplot()        # Violin plot
sns.boxenplot()         # Boxen plot
sns.pointplot()         # Point plot
sns.regplot()           # Regression plot
sns.residplot()         # Residual plot
sns.heatmap()           # Heatmap
sns.clustermap()        # Clustered heatmap
sns.jointplot()         # Joint plot
sns.pairplot()          # Pair plot
```

## 3. Relational Plot Functions

```python
sns.relplot()           # Relational plot
sns.scatterplot()       # Scatter plot
sns.lineplot()          # Line plot
```

## 4. Distribution Plot Functions

```python
sns.displot()           # Distribution plot
sns.histplot()          # Histogram
sns.kdeplot()           # Density plot
sns.ecdfplot()          # Cumulative distribution plot
sns.rugplot()           # Rug plot
```

## 5. Categorical Plot Functions

```python
sns.catplot()           # Categorical plot
sns.stripplot()         # Strip plot
sns.swarmplot()         # Swarm plot
sns.boxplot()           # Box plot
sns.violinplot()        # Violin plot
sns.boxenplot()         # Boxen plot
sns.pointplot()         # Point plot
sns.barplot()           # Bar plot
sns.countplot()         # Count plot
```

## 6. Regression Plot Functions

```python
sns.regplot()           # Regression plot
sns.lmplot()            # Linear model plot
sns.residplot()         # Residual plot
```

## 7. Matrix Plot Functions

```python
sns.heatmap()           # Heatmap
sns.clustermap()        # Clustered heatmap
```

## 8. Multi-Plot Functions

```python
sns.pairplot()          # Pairwise relationships
sns.jointplot()         # Joint distribution
sns.pairgrid()          # PairGrid object
sns.jointgrid()         # JointGrid object
sns.FacetGrid()         # Facet grid
sns.PairGrid()          # Pair grid
sns.JointGrid()         # Joint grid
```

## 9. Plot Customization Parameters

```python
data                # Dataset
x                   # X-axis variable
y                   # Y-axis variable
hue                 # Group by color
size                # Group by size
style               # Group by marker or line style
palette             # Color palette
color               # Single color
alpha               # Transparency
marker              # Marker style
markers             # Multiple marker styles
linestyle           # Line style
linewidth           # Line width
edgecolor           # Border color
legend              # Display legend
ax                  # Matplotlib axes
```

## 10. Histogram Parameters

```python
bins                # Number of bins
binwidth            # Width of bins
binrange            # Range of bins
stat                # Histogram statistic
common_bins         # Share bins across groups
common_norm         # Share normalization
cumulative          # Cumulative histogram
element             # Bar, step or poly
fill                # Fill histogram
multiple            # Layer, stack, dodge or fill
kde                 # Add KDE curve
```

Example:

```python
sns.histplot(
    data=df,
    x="Age",
    bins=20,
    kde=True,
    color="blue"
)

plt.show()
```

## 11. Scatter Plot Parameters

```python
x                   # X-axis variable
y                   # Y-axis variable
hue                 # Group by color
size                # Marker size
style               # Marker style
palette             # Color palette
sizes               # Size range
markers             # Marker types
alpha               # Transparency
legend              # Show legend
```

Example:

```python
sns.scatterplot(
    data=df,
    x="Age",
    y="Salary",
    hue="Gender",
    size="Salary",
    palette="viridis"
)

plt.show()
```

## 12. Bar Plot Parameters

```python
x                   # X-axis variable
y                   # Y-axis variable
hue                 # Group by color
data                # Dataset
order               # Category order
hue_order           # Hue category order
estimator           # Statistical function
errorbar            # Error bar method
n_boot              # Bootstrap iterations
seed                # Random seed
capsize             # Error bar cap size
dodge               # Separate hue groups
width               # Bar width
palette             # Color palette
```

Example:

```python
sns.barplot(
    data=df,
    x="Gender",
    y="Salary",
    hue="Department",
    palette="Set2"
)

plt.show()
```

## 13. Box Plot Parameters

```python
x                   # X-axis variable
y                   # Y-axis variable
hue                 # Group by color
data                # Dataset
order               # Category order
hue_order           # Hue category order
orient              # Plot orientation
color               # Box color
palette             # Color palette
width               # Box width
dodge               # Separate hue groups
fliersize           # Outlier marker size
linewidth           # Border width
whis                # Whisker length
```

Example:

```python
sns.boxplot(
    data=df,
    x="Gender",
    y="Salary",
    hue="Gender",
    palette="Set2"
)

plt.show()
```

## 14. Violin Plot Parameters

```python
x                   # X-axis variable
y                   # Y-axis variable
hue                 # Group by color
data                # Dataset
order               # Category order
palette             # Color palette
inner               # Inner representation
split               # Split violins
scale               # Deprecated in newer versions
density_norm        # Density normalization
bw_method           # Bandwidth method
cut                 # Extend density beyond data
width               # Violin width
```

Example:

```python
sns.violinplot(
    data=df,
    x="Gender",
    y="Salary",
    hue="Gender",
    palette="Set3",
    inner="quart"
)

plt.show()
```

## 15. Heatmap Parameters

```python
data                # Matrix or DataFrame
vmin                # Minimum color value
vmax                # Maximum color value
cmap                # Color map
center              # Center color value
robust              # Robust color limits
annot               # Display values
fmt                 # Number format
linewidths          # Cell border width
linecolor           # Cell border color
cbar                # Show color bar
cbar_kws            # Color bar settings
square              # Square cells
mask                # Hide selected cells
```

Example:

```python
correlation = df.corr(numeric_only=True)

sns.heatmap(
    correlation,
    annot=True,
    cmap="coolwarm",
    linewidths=0.5,
    fmt=".2f"
)

plt.show()
```

## 16. Pair Plot Parameters

```python
data                # Dataset
hue                 # Group by color
vars                # Select variables
x_vars              # X-axis variables
y_vars              # Y-axis variables
kind                # Scatter or KDE
diag_kind           # Histogram or KDE
palette             # Color palette
markers             # Marker styles
corner              # Show lower triangle only
height              # Plot height
aspect              # Plot aspect ratio
```

Example:

```python
sns.pairplot(
    df,
    hue="Gender",
    diag_kind="hist",
    corner=True
)

plt.show()
```

## 17. Joint Plot Parameters

```python
data                # Dataset
x                   # X-axis variable
y                   # Y-axis variable
hue                 # Group by color
kind                # Scatter, KDE, hist, hex
height              # Figure height
ratio               # Joint plot ratio
space               # Plot spacing
palette             # Color palette
```

Example:

```python
sns.jointplot(
    data=df,
    x="Age",
    y="Salary",
    kind="reg"
)

plt.show()
```

## 18. Color Palette Functions

```python
sns.color_palette()         # Get color palette
sns.set_palette()           # Set color palette
sns.husl_palette()           # HUSL palette
sns.hls_palette()            # HLS palette
sns.cubehelix_palette()      # Cubehelix palette
sns.dark_palette()           # Dark palette
sns.light_palette()          # Light palette
sns.diverging_palette()      # Diverging palette
sns.blend_palette()           # Blend colors
sns.mpl_palette()             # Matplotlib palette
```

Common palettes:

```python
"deep"
"muted"
"bright"
"pastel"
"dark"
"colorblind"
"viridis"
"magma"
"plasma"
"coolwarm"
"Spectral"
"Set1"
"Set2"
"Set3"
```

## 19. Style and Theme Functions

```python
sns.set_theme()              # Set complete theme
sns.set_style()              # Set background style
sns.axes_style()             # Get style settings
sns.set_context()            # Set plotting context
sns.plotting_context()       # Get context settings
sns.despine()                # Remove top and right borders
sns.reset_defaults()         # Reset Matplotlib defaults
sns.reset_orig()             # Reset original settings
```

Available styles:

```python
"darkgrid"
"whitegrid"
"dark"
"white"
"ticks"
```

Available contexts:

```python
"paper"
"notebook"
"talk"
"poster"
```

## 20. Data and Utility Functions

```python
sns.load_dataset()           # Load example dataset
sns.get_dataset_names()      # Get dataset names
sns.axes_style()             # Get axes style
sns.plotting_context()       # Get plotting context
sns.move_legend()             # Move existing legend
sns.set_hls_values()          # Modify HLS color values
sns.choose_colorbrewer_palette() # Choose ColorBrewer palette
sns.choose_cubehelix_palette()  # Choose cubehelix palette
sns.choose_dark_palette()     # Choose dark palette
sns.choose_light_palette()    # Choose light palette
sns.choose_diverging_palette() # Choose diverging palette
```

## 21. Complete Practical Example

```python
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd

# Load dataset
df = sns.load_dataset("tips")

# Set theme
sns.set_theme(style="whitegrid")

# Create figure
plt.figure(figsize=(10, 6))

# Create scatter plot
sns.scatterplot(
    data=df,
    x="total_bill",
    y="tip",
    hue="sex",
    size="size",
    palette="viridis"
)

# Title and labels
plt.title("Restaurant Tips Analysis")
plt.xlabel("Total Bill")
plt.ylabel("Tip")

# Display legend
plt.legend()

# Layout
plt.tight_layout()

# Save graph
plt.savefig("seaborn_graph.png", dpi=300)

# Show graph
plt.show()
```

## 22. Official Documentation

Seaborn Documentation:
https://seaborn.pydata.org/

Seaborn API Reference:
https://seaborn.pydata.org/api.html

Seaborn Examples:
https://seaborn.pydata.org/examples/index.html

'''
