'''
# Matplotlib – Complete Functions Guide

## 1. Import Matplotlib

```python
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
```

## 2. Basic Plotting Functions

```python
plt.plot()          # Line plot
plt.scatter()       # Scatter plot
plt.bar()           # Vertical bar chart
plt.barh()          # Horizontal bar chart
plt.hist()          # Histogram
plt.pie()           # Pie chart
plt.boxplot()       # Box plot
plt.violinplot()    # Violin plot
plt.stem()          # Stem plot
plt.step()          # Step plot
plt.stackplot()     # Stacked area plot
plt.fill_between()  # Fill area between curves
plt.errorbar()      # Error bar plot
plt.hexbin()        # Hexagonal binning plot
plt.eventplot()     # Event plot
plt.ecdf()          # Empirical cumulative distribution
```

## 3. Title and Label Functions

```python
plt.title()       # Set graph title
plt.xlabel()      # Set X-axis label
plt.ylabel()      # Set Y-axis label
plt.suptitle()    # Set overall figure title
plt.legend()      # Display legend
plt.text()        # Add text
plt.annotate()    # Add annotation
plt.figtext()     # Add figure text
```

## 4. Figure and Subplot Functions

```python
plt.figure()           # Create new figure
plt.subplots()         # Create figure and axes
plt.subplot()          # Create subplot
plt.subplots_adjust()  # Adjust subplot spacing
plt.tight_layout()     # Automatically adjust layout
plt.sca()              # Set current axes
plt.scf()              # Set current figure
plt.gcf()              # Get current figure
plt.gca()              # Get current axes
plt.close()            # Close figure
plt.clf()              # Clear entire figure
plt.cla()              # Clear current axes
```

## 5. Line Styling Parameters

```python
color              # Set line color
linestyle          # Set line style
linewidth          # Set line width
marker             # Set marker style
markersize         # Set marker size
markerfacecolor    # Set marker fill color
markeredgecolor    # Set marker border color
markeredgewidth    # Set marker border width
alpha              # Set transparency
label              # Set legend name
drawstyle          # Set drawing style
zorder             # Set drawing order
```

### Line Styles

```python
"-"     # Solid line
"--"    # Dashed line
"-."    # Dash-dot line
":"     # Dotted line
```

### Marker Styles

```python
"o"     # Circle
"s"     # Square
"^"     # Triangle
"*"     # Star
"+"     # Plus
"x"     # Cross
"."     # Point
"D"     # Diamond
```

### Colors

```python
"red"
"green"
"blue"
"black"
"yellow"
"orange"
"purple"
"pink"
"cyan"
"magenta"
"gray"
```

## 6. Axis Customization Functions

```python
plt.xlim()          # Set X-axis limits
plt.ylim()          # Set Y-axis limits
plt.xticks()        # Set X-axis ticks
plt.yticks()        # Set Y-axis ticks
plt.tick_params()   # Customize ticks
plt.axis()          # Configure axis
plt.grid()          # Display grid
plt.margins()       # Set margins
plt.xscale()        # Set X-axis scale
plt.yscale()        # Set Y-axis scale
plt.minorticks_on() # Enable minor ticks
plt.minorticks_off()# Disable minor ticks
```

## 7. Bar Chart Functions and Parameters

```python
plt.bar()       # Vertical bar chart
plt.barh()      # Horizontal bar chart

width           # Bar width
height          # Bar height
bottom          # Bar starting position
align           # Bar alignment
color           # Bar color
edgecolor       # Border color
linewidth       # Border width
tick_label      # Category labels
xerr            # Horizontal error bars
yerr            # Vertical error bars
capsize         # Error bar cap size
```

## 8. Histogram Functions and Parameters

```python
plt.hist()       # Create histogram

bins             # Number of bins
range            # Set data range
density          # Normalize histogram
cumulative       # Cumulative histogram
histtype         # Histogram type
orientation      # Horizontal or vertical
rwidth           # Relative bar width
log              # Logarithmic scale
stacked          # Stacked histogram
```

## 9. Pie Chart Functions and Parameters

```python
plt.pie()        # Create pie chart

labels           # Category names
autopct          # Display percentages
explode          # Separate a slice
shadow           # Add shadow
startangle       # Set starting angle
colors           # Set slice colors
counterclock     # Set direction
wedgeprops       # Customize slices
textprops        # Customize text
pctdistance      # Percentage text distance
labeldistance    # Label distance
```

## 10. Scatter Plot Functions and Parameters

```python
plt.scatter()    # Create scatter plot

s                # Marker size
c                # Marker color
marker           # Marker shape
cmap             # Set color map
alpha            # Transparency
edgecolors       # Marker border color
linewidths       # Border width
vmin             # Minimum color value
vmax             # Maximum color value
```

## 11. Image and Color Functions

```python
plt.imshow()      # Display image or 2D data
plt.colorbar()    # Display color bar
plt.matshow()     # Display matrix
plt.clim()        # Set color limits
plt.set_cmap()    # Set default colormap
plt.get_cmap()    # Get colormap
```

## 12. Save and Display Functions

```python
plt.show()       # Display graph
plt.savefig()    # Save graph
plt.close()      # Close graph
plt.pause()      # Pause interactive plotting
plt.draw()       # Redraw current figure
plt.ion()        # Enable interactive mode
plt.ioff()       # Disable interactive mode
```

## 13. Axes Functions (Object-Oriented Matplotlib)

```python
ax.plot()              # Line plot
ax.scatter()           # Scatter plot
ax.bar()               # Vertical bar chart
ax.barh()              # Horizontal bar chart
ax.hist()              # Histogram
ax.pie()               # Pie chart
ax.boxplot()           # Box plot
ax.violinplot()        # Violin plot
ax.imshow()            # Display image

ax.set_title()         # Set title
ax.set_xlabel()        # Set X-axis label
ax.set_ylabel()        # Set Y-axis label
ax.set_xlim()          # Set X-axis limits
ax.set_ylim()          # Set Y-axis limits
ax.set_xticks()        # Set X-axis ticks
ax.set_yticks()        # Set Y-axis ticks
ax.set_xticklabels()   # Set X-axis tick labels
ax.set_yticklabels()   # Set Y-axis tick labels

ax.legend()            # Add legend
ax.grid()              # Add grid
ax.text()              # Add text
ax.annotate()          # Add annotation
ax.axhline()           # Draw horizontal line
ax.axvline()           # Draw vertical line
ax.axhspan()           # Highlight horizontal region
ax.axvspan()           # Highlight vertical region
ax.fill_between()      # Fill between curves

ax.twinx()             # Create second Y-axis
ax.twiny()             # Create second X-axis
ax.set_aspect()        # Set aspect ratio
ax.set_facecolor()     # Set background color
ax.set_xscale()        # Set X-axis scale
ax.set_yscale()        # Set Y-axis scale
```

## 14. Figure Functions

```python
fig.suptitle()          # Set figure title
fig.add_subplot()       # Add subplot
fig.add_axes()          # Add axes
fig.colorbar()          # Add color bar
fig.legend()            # Add figure legend
fig.savefig()           # Save figure
fig.set_size_inches()   # Change figure size
fig.set_facecolor()     # Change background
fig.tight_layout()      # Adjust layout
fig.subplots_adjust()   # Adjust subplot spacing
fig.clear()             # Clear figure
fig.clf()               # Clear figure
```

## 15. Complete Practical Example

```python
import matplotlib.pyplot as plt
import numpy as np

# Data
x = np.array([1, 2, 3, 4, 5])
y = np.array([10, 20, 15, 30, 25])

# Create figure
fig, ax = plt.subplots(figsize=(10, 6))

# Line plot
ax.plot(
    x, y,
    color="blue",
    linestyle="-",
    linewidth=2,
    marker="o",
    markersize=8,
    label="Sales"
)

# Title and labels
ax.set_title("Sales Analysis")
ax.set_xlabel("Month")
ax.set_ylabel("Sales")

# Axis settings
ax.set_xlim(0, 6)
ax.set_ylim(0, 35)

# Grid
ax.grid(True, linestyle="--", alpha=0.5)

# Legend
ax.legend()

# Annotation
ax.annotate(
    "Highest Sales",
    xy=(4, 30),
    xytext=(3, 33),
    arrowprops=dict(arrowstyle="->")
)

# Layout
plt.tight_layout()

# Save
plt.savefig("sales.png", dpi=300)

# Display
plt.show()
```

## 16. Official Documentation

https://matplotlib.org/stable/api/pyplot_summary.html

https://matplotlib.org/stable/api/axes_api.html

https://matplotlib.org/stable/gallery/index.html


'''
