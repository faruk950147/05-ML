'''

# Pandas – Complete Functions Guide

## 1. Import Pandas

```python
import pandas as pd
import numpy as np
```

## 2. Creating DataFrames and Series

```python
pd.DataFrame()          # Create DataFrame
pd.Series()             # Create Series
pd.Index()              # Create Index
pd.RangeIndex()         # Create RangeIndex
pd.date_range()         # Create date range
pd.period_range()       # Create period range
pd.timedelta_range()   # Create timedelta range
pd.Categorical()        # Create categorical data
pd.CategoricalDtype()   # Define categorical data type
pd.array()              # Create pandas array
pd.Interval()           # Create interval
pd.IntervalIndex()      # Create interval index
```

## 3. Reading Data Functions

```python
pd.read_csv()           # Read CSV file
pd.read_excel()         # Read Excel file
pd.read_json()          # Read JSON file
pd.read_html()          # Read HTML tables
pd.read_xml()           # Read XML file
pd.read_sql()           # Read SQL query
pd.read_sql_query()     # Read SQL query
pd.read_sql_table()     # Read SQL table
pd.read_parquet()       # Read Parquet file
pd.read_feather()       # Read Feather file
pd.read_pickle()        # Read Pickle file
pd.read_orc()           # Read ORC file
pd.read_sas()           # Read SAS file
pd.read_stata()         # Read Stata file
pd.read_spss()          # Read SPSS file
pd.read_fwf()           # Read fixed-width file
pd.read_clipboard()     # Read clipboard data
```

## 4. Writing and Saving Data Functions

```python
df.to_csv()             # Save as CSV
df.to_excel()           # Save as Excel
df.to_json()            # Save as JSON
df.to_html()            # Save as HTML
df.to_xml()             # Save as XML
df.to_sql()             # Save to SQL database
df.to_parquet()         # Save as Parquet
df.to_feather()         # Save as Feather
df.to_pickle()          # Save as Pickle
df.to_orc()             # Save as ORC
df.to_stata()           # Save as Stata
df.to_latex()           # Save as LaTeX
df.to_markdown()        # Save as Markdown
df.to_dict()            # Convert to dictionary
df.to_numpy()           # Convert to NumPy array
df.to_records()         # Convert to records
df.to_string()          # Convert to string
df.to_clipboard()       # Copy to clipboard
```

## 5. Viewing and Inspecting Data

```python
df.head()               # First 5 rows
df.tail()               # Last 5 rows
df.sample()             # Random rows
df.info()               # DataFrame information
df.describe()           # Statistical summary
df.shape                # Number of rows and columns
df.size                 # Total number of elements
df.ndim                 # Number of dimensions
df.columns              # Column names
df.index                # Row index
df.dtypes               # Data types
df.values               # Data values
df.axes                 # Row and column axes
df.empty                # Check whether empty
df.memory_usage()       # Memory usage
df.select_dtypes()      # Select columns by data type
df.keys()               # Column labels
df.get()                # Get a column or value
```

## 6. Selecting and Accessing Data

```python
df["column"]            # Select one column
df[["col1", "col2"]]    # Select multiple columns
df.loc[]                # Label-based selection
df.iloc[]               # Position-based selection
df.at[]                 # Access one value by label
df.iat[]                # Access one value by position
df.filter()             # Filter rows or columns by labels
df.query()              # Filter using expression
df.where()              # Keep values matching condition
df.mask()               # Replace values matching condition
df.isin()               # Check membership
df.xs()                 # Select cross-section
df.take()               # Select positions
```

## 7. Adding and Removing Columns or Rows

```python
df["new_column"] = values    # Add new column
df.insert()                  # Insert column
df.assign()                  # Add or modify columns
df.pop()                     # Remove and return column
df.drop()                    # Remove rows or columns
df.dropna()                  # Remove missing values
df.drop_duplicates()         # Remove duplicate rows
df.rename()                  # Rename rows or columns
df.set_axis()                # Set axis labels
df.set_index()               # Set a column as index
df.reset_index()             # Reset index
df.reindex()                 # Change index or columns
df.rename_axis()             # Rename index axis
```

## 8. Handling Missing Values

```python
df.isna()                    # Detect missing values
df.isnull()                  # Detect missing values
df.notna()                   # Detect non-missing values
df.notnull()                 # Detect non-missing values
df.dropna()                  # Remove missing values
df.fillna()                  # Fill missing values
df.ffill()                   # Forward fill
df.bfill()                   # Backward fill
df.interpolate()             # Interpolate missing values
df.replace()                 # Replace values
df.mean()                    # Calculate mean
df.median()                  # Calculate median
df.mode()                    # Calculate mode
```

## 9. Sorting Functions

```python
df.sort_values()             # Sort by column values
df.sort_index()              # Sort by index
df.nlargest()                # Get largest values
df.nsmallest()               # Get smallest values
df.rank()                    # Calculate ranks
df.argsort()                 # Get sorting indices for values
```

## 10. Statistical Functions

```python
df.sum()                     # Sum
df.mean()                    # Mean
df.median()                  # Median
df.mode()                    # Mode
df.min()                     # Minimum
df.max()                     # Maximum
df.std()                     # Standard deviation
df.var()                     # Variance
df.count()                   # Count non-missing values
df.size                      # Total elements
df.quantile()                # Quantile
df.corr()                    # Correlation
df.corrwith()                # Correlation with another object
df.cov()                     # Covariance
df.cumsum()                  # Cumulative sum
df.cumprod()                 # Cumulative product
df.cummax()                  # Cumulative maximum
df.cummin()                  # Cumulative minimum
df.diff()                    # Difference
df.pct_change()              # Percentage change
df.abs()                     # Absolute values
df.round()                   # Round values
df.clip()                    # Limit values
df.skew()                    # Skewness
df.kurt()                    # Kurtosis
df.sem()                     # Standard error of mean
df.mad()                     # Mean absolute deviation (removed in newer pandas)
```

## 11. GroupBy Functions

```python
df.groupby()                 # Group data
grouped.sum()                # Sum by group
grouped.mean()               # Mean by group
grouped.median()             # Median by group
grouped.min()                # Minimum by group
grouped.max()                # Maximum by group
grouped.count()              # Count by group
grouped.size()               # Group sizes
grouped.std()                # Standard deviation
grouped.var()                # Variance
grouped.agg()                # Multiple aggregations
grouped.aggregate()          # Aggregate data
grouped.apply()              # Apply custom function
grouped.transform()          # Transform grouped data
grouped.filter()             # Filter groups
grouped.first()              # First value
grouped.last()               # Last value
grouped.nunique()             # Unique count
grouped.value_counts()       # Value counts
```

## 12. Combining and Merging Data

```python
pd.concat()                  # Concatenate DataFrames
pd.merge()                   # Merge DataFrames
pd.merge_ordered()           # Ordered merge
pd.merge_asof()              # Merge by nearest key
df.join()                    # Join DataFrames
df.append()                  # Deprecated/removed; use pd.concat()
df.combine()                 # Combine DataFrames
df.combine_first()           # Combine using non-null values
df.update()                  # Update existing values
df.align()                   # Align two objects
```

## 13. Duplicate and Unique Functions

```python
df.duplicated()              # Detect duplicates
df.drop_duplicates()         # Remove duplicates
df.unique()                  # Unique values (Series)
df.nunique()                 # Count unique values
df.value_counts()            # Count value frequencies
df.factorize()               # Encode values as integer codes
pd.unique()                  # Get unique values
pd.factorize()               # Factorize values
```

## 14. String Functions

Use `.str` with a Series containing strings.

```python
df["name"].str.lower()           # Lowercase
df["name"].str.upper()           # Uppercase
df["name"].str.title()           # Title case
df["name"].str.capitalize()      # Capitalize
df["name"].str.strip()           # Remove surrounding spaces
df["name"].str.lstrip()          # Remove left spaces
df["name"].str.rstrip()          # Remove right spaces
df["name"].str.len()             # String length
df["name"].str.split()           # Split strings
df["name"].str.join()            # Join strings
df["name"].str.replace()         # Replace text
df["name"].str.contains()        # Check substring
df["name"].str.startswith()      # Check starting text
df["name"].str.endswith()        # Check ending text
df["name"].str.find()            # Find substring position
df["name"].str.count()           # Count occurrences
df["name"].str.slice()           # Slice strings
df["name"].str.extract()         # Extract regex groups
df["name"].str.extractall()      # Extract all regex matches
df["name"].str.match()           # Match regular expression
df["name"].str.fullmatch()       # Full regex match
df["name"].str.isalpha()         # Check alphabetic
df["name"].str.isdigit()         # Check digits
df["name"].str.isnumeric()       # Check numeric characters
df["name"].str.isalnum()         # Check alphanumeric
df["name"].str.isspace()         # Check whitespace
df["name"].str.pad()             # Pad strings
df["name"].str.zfill()           # Add leading zeros
```

## 15. Date and Time Functions

```python
pd.to_datetime()             # Convert to datetime
pd.to_timedelta()            # Convert to timedelta
pd.date_range()              # Generate date range
pd.period_range()            # Generate period range
pd.Timestamp()               # Create timestamp
pd.Timedelta()               # Create time duration
pd.Period()                  # Create period

df["date"].dt.year           # Extract year
df["date"].dt.month          # Extract month
df["date"].dt.day            # Extract day
df["date"].dt.hour           # Extract hour
df["date"].dt.minute         # Extract minute
df["date"].dt.second         # Extract second
df["date"].dt.dayofweek      # Day of week
df["date"].dt.day_name()     # Day name
df["date"].dt.month_name()   # Month name
df["date"].dt.date           # Date only
df["date"].dt.time           # Time only
df["date"].dt.quarter        # Quarter
df["date"].dt.is_month_end   # Check month end
df["date"].dt.is_month_start # Check month start
df["date"].dt.is_leap_year   # Check leap year
df["date"].dt.days_in_month  # Days in month
df["date"].dt.strftime()     # Format datetime
df["date"].dt.normalize()    # Normalize time
```

## 16. Apply and Function Operations

```python
df.apply()                   # Apply function
df.map()                     # Map values (Series)
df.applymap()                # Deprecated; use DataFrame.map()
df.transform()               # Transform data
df.pipe()                    # Apply function to object
df.agg()                     # Aggregate
df.aggregate()               # Aggregate
df.eval()                    # Evaluate expression
df.assign()                  # Create calculated columns
```

## 17. Reshaping Functions

```python
df.pivot()                   # Reshape DataFrame
df.pivot_table()             # Create pivot table
df.melt()                    # Convert wide to long format
df.stack()                   # Move columns into index
df.unstack()                 # Move index into columns
df.explode()                 # Expand list-like values
df.transpose()               # Transpose DataFrame
df.T                         # Transpose
df.swaplevel()               # Swap index levels
df.reorder_levels()          # Reorder index levels
df.wide_to_long()             # Convert wide data to long
pd.crosstab()                # Frequency table
pd.wide_to_long()            # Reshape wide to long
```

## 18. Window Functions

```python
df.rolling()                 # Rolling window
df.expanding()               # Expanding window
df.ewm()                     # Exponentially weighted window

window.mean()                # Rolling mean
window.sum()                 # Rolling sum
window.min()                 # Rolling minimum
window.max()                 # Rolling maximum
window.std()                 # Rolling standard deviation
window.var()                 # Rolling variance
window.median()              # Rolling median
window.count()               # Rolling count
window.corr()                # Rolling correlation
window.apply()               # Apply custom window function
```

## 19. Categorical Data Functions

```python
df["category"].astype("category")  # Convert to category
df["category"].cat.codes           # Get category codes
df["category"].cat.categories      # Get categories
df["category"].cat.ordered         # Check category order
df["category"].cat.add_categories()# Add categories
df["category"].cat.remove_categories() # Remove categories
df["category"].cat.rename_categories() # Rename categories
df["category"].cat.reorder_categories()# Reorder categories
df["category"].cat.set_categories()    # Set categories
df["category"].cat.remove_unused_categories() # Remove unused
```

## 20. Index Functions

```python
df.set_index()               # Set index
df.reset_index()             # Reset index
df.reindex()                 # Reindex
df.rename_axis()             # Rename axis
df.sort_index()              # Sort index
df.swaplevel()               # Swap index levels
df.droplevel()               # Remove index level
df.get_level_values()        # Get index level values
df.index.is_unique           # Check unique index
df.index.duplicated()        # Check duplicate index
df.index.to_list()           # Convert index to list
df.index.tolist()            # Convert index to list
```

## 21. Options and Display Functions

```python
pd.set_option()              # Set pandas option
pd.get_option()              # Get pandas option
pd.reset_option()            # Reset pandas option
pd.describe_option()         # Describe pandas options
pd.option_context()          # Temporarily set options

pd.set_option("display.max_rows", 100)
pd.set_option("display.max_columns", 50)
pd.set_option("display.max_colwidth", 100)
pd.set_option("display.width", 1000)
```

## 22. Pandas Testing Functions

```python
pd.testing.assert_frame_equal()   # Compare DataFrames
pd.testing.assert_series_equal()  # Compare Series
pd.testing.assert_index_equal()   # Compare Index objects
pd.testing.assert_extension_array_equal() # Compare extension arrays
```

## 23. Complete Practical Example

```python
import pandas as pd
import numpy as np

# Create DataFrame
data = {
    "Name": ["Rahim", "Karim", "Hasan", "Sakib", "Nayeem"],
    "Age": [22, 25, 23, 24, 22],
    "Salary": [20000, 30000, 25000, 35000, 28000],
    "Department": ["IT", "HR", "IT", "Finance", "HR"]
}

df = pd.DataFrame(data)

# Display data
print(df.head())
print(df.tail())
print(df.info())
print(df.describe())

# Select columns
print(df["Name"])
print(df[["Name", "Salary"]])

# Filter data
print(df[df["Age"] > 22])
print(df[df["Salary"] > 25000])

# Add column
df["Bonus"] = df["Salary"] * 0.10

# Update values
df.loc[df["Age"] > 23, "Bonus"] = 5000

# Sorting
print(df.sort_values("Salary"))
print(df.sort_values("Salary", ascending=False))

# Statistics
print(df["Salary"].mean())
print(df["Salary"].median())
print(df["Salary"].max())
print(df["Salary"].min())
print(df["Salary"].sum())

# Grouping
print(df.groupby("Department")["Salary"].mean())

# Missing values
print(df.isnull().sum())
df.fillna(0, inplace=True)

# Remove duplicates
df.drop_duplicates(inplace=True)

# Rename columns
df.rename(columns={"Name": "Student_Name"}, inplace=True)

# Correlation
print(df.select_dtypes(include="number").corr())

# Save CSV
df.to_csv("output.csv", index=False)

# Display final DataFrame
print(df)
```

## 24. Official Pandas Documentation

Official Website:
https://pandas.pydata.org/

Pandas API Reference:
https://pandas.pydata.org/docs/reference/index.html

Pandas User Guide:
https://pandas.pydata.org/docs/user_guide/index.html

Pandas Getting Started:
https://pandas.pydata.org/docs/getting_started/index.html

'''
