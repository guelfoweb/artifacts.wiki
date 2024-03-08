# Detecting the family name of an unknown APK malware using euclidean distance

From [Understanding Different Distance Measures](https://www.linkedin.com/pulse/understanding-different-distance-measures-tiago-davi-1f/):

**Euclidean distance** is a suitable measure for assessing similarity or dissimilarity between points in a continuous space. It works effectively with numeric data points that have equal importance across dimensions. This distance measure is commonly utilized in clustering algorithms such as K-means.

In our case, we have the following json dataset called [patterns](https://github.com/guelfoweb/artifacts/blob/main/data/patterns.json) which contains information about **27 APK samples**: `permission`, `application` and `intent`.

### Dataset example

```json
{
    "name": ["Brata", "Octo", "CryCrypto", "DAAM", ...],
    "permission": [
        ["android.permission.ACCESS_NOTIFICATION_POLICY", "android.permission.ACTION_MANAGE_OVERLAY_PERMISSION", ...],
        ["android.permission.ACCESS_NETWORK_STATE", "android.permission.ACCESS_NOTIFICATION_POLICY", ...],
        ["android.permission.ACCESS_NETWORK_STATE", "android.permission.FOREGROUND_SERVICE", ...],
        ["android.permission.ACCESS_BACKGROUND_LOCATION", "android.permission.ACCESS_COARSE_LOCATION", ...]
    ],
    "application": [
        ["com.bradesco", "com.bradesco.netempresa", ...],
        ["com.redstreetlf", "com.redstreetlf.JhkZCxlv", ...],
        ["com.crydroid", "com.crydroid.receivers.BootCompletedReceiver", ...],
        ["com.android.browser.permission.READ", "com.android.callservice", ...]
    ],
    "intent": [
        ["android.intent.action.BOOT", "android.intent.action.CALL", ...],
        ["android.intent.action.BOOT", "android.intent.action.DREAMING", ...],
        ["android.intent.action.BOOT", "android.intent.action.MAIN", ...],
        ["android.intent.action.ACTION", "android.intent.action.BOOT", ...]
    ],
    ...
}
```

### Let's start loading the dataset file with `Pandas`

```python
import pandas as pd

# Load dataset
data = pd.read_json("patterns.json")

# Let's create a pandas DataFrame
df = pd.DataFrame(data)

```

`df.head()`

```bash
        name                                         permission                                        application                                             intent
0      Brata  [android.permission.ACCESS_NOTIFICATION_POLICY...  [com.bradesco, com.bradesco.netempresa, com.go...  [android.intent.action.BOOT, android.intent.ac...
1       Octo  [android.permission.ACCESS_NETWORK_STATE, andr...  [com.redstreetlf, com.redstreetlf.JhkZCxlv, co...  [android.intent.action.BOOT, android.intent.ac...
2  CryCrypto  [android.permission.ACCESS_NETWORK_STATE, andr...  [com.crydroid, com.crydroid.receivers.BootComp...  [android.intent.action.BOOT, android.intent.ac...
3       DAAM  [android.permission.ACCESS_BACKGROUND_LOCATION...  [com.android.browser.permission.READ, com.andr...  [android.intent.action.ACTION, android.intent....
4  DroidJack  [android.permission.ACCESS_FINE_LOCATION, andr...              [com.android.browser.permission.READ]  [android.intent.action.BOOT, android.intent.ac...
```
### We assume these are the features of the new APK malware

```
new_malware = {
    "name": "NewMalware",
    "permission": [
        "android.permission.ACCESS_NETWORK_STATE",
        "android.permission.CAMERA",
        "android.permission.WRITE_EXTERNAL_STORAGE"
        ...
    ],
    "application": [
        "com.newmalware"
        ...
    ],
    "intent": [
        "android.intent.action.MAIN"
        ...
    ]
}
```
### Now let's add new_malware to the DataFrame

```python
df = pd.concat([df, pd.DataFrame([new_malware])], ignore_index=True)
```

`df`

```bash
        name                                         permission                                        application                                             intent
0      Brata  [android.permission.ACCESS_NOTIFICATION_POLICY...  [com.bradesco, com.bradesco.netempresa, com.go...  [android.intent.action.BOOT, android.intent.ac...
1       Octo  [android.permission.ACCESS_NETWORK_STATE, andr...  [com.redstreetlf, com.redstreetlf.JhkZCxlv, co...  [android.intent.action.BOOT, android.intent.ac...
2  CryCrypto  [android.permission.ACCESS_NETWORK_STATE, andr...  [com.crydroid, com.crydroid.receivers.BootComp...  [android.intent.action.BOOT, android.intent.ac...
3       DAAM  [android.permission.ACCESS_BACKGROUND_LOCATION...  [com.android.browser.permission.READ, com.andr...  [android.intent.action.ACTION, android.intent....
4  DroidJack  [android.permission.ACCESS_FINE_LOCATION, andr...              [com.android.browser.permission.READ]  [android.intent.action.BOOT, android.intent.ac...
...
27 NewMalware  [android.permission.ACCESS_BACKGROUND_LOCATION...  [com.bujabizumogepi.pelo.fumudafukomoye.fuku, ...  [.intent.action.PROCESS, aimp.intent.action.CR...

```

### Features and [Dummy variables](https://en.wikipedia.org/wiki/Dummy_variable_(statistics))

```python
# We define the features
X = df[['permission', 'application', 'intent']]

# We encode the features as dummy variables
X = pd.get_dummies(X.apply(lambda x: pd.Series(x).astype(str).str.join(','), axis=1))

```

### Euclidean distance function

It requires the dataframe `df` and features `X` as arguments.

```python
import numpy as np
from sklearn.metrics.pairwise import euclidean_distances

def _euclidean_distances(df, X):
        # Euclidean distance between new_malware and the others in the dataset
        distances = euclidean_distances(X.iloc[-1].values.reshape(1, -1), X.iloc[:-1])

        # We find the most similar malware based on the minimum distance
        most_similar_index = np.argmin(distances)
        most_similar_malware_name = df.iloc[most_similar_index]['name']
        min_distance = distances[0][most_similar_index]

        # Convert euclidean distance to percentage
        percentage = float(max(0, 100 - min_distance))

        print(f"The new malware is most similar to '{most_similar_malware_name}' with a Euclidean distance of {min_distance} or {percentage}%.")

```

### Call the function

```python
_euclidean_distances(df, X)
```

```bash
The new malware is most similar to 'Brata' with a Euclidean distance of 2.449489742783178 or 97.55051025721683%.
```
