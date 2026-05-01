import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

# 1. 读取数据
# =======================
df = pd.read_csv("student-mat.csv", sep=';')

print("数据规模：", df.shape)
print("\n前5行数据：")
print(df.head())

print("\n数据信息：")
print(df.info())

# 2. 选择需要的字段（SQL思维）
# =======================
df = df[["studytime", "failures", "absences", "G3"]]

print("\n筛选后的数据：")
print(df.head())

# 3. 数据清洗
# =======================

# 查看缺失值
print("\n缺失值情况：")
print(df.isnull().sum())

# 删除异常缺课值（真实工作常见步骤）
df = df[df["absences"] < 60]

print("\n清洗后数据规模：", df.shape)

# 4. 数据分析（groupby 核心）
# =======================

print("\n学习时间 vs 平均成绩：")
print(df.groupby("studytime")["G3"].mean())

print("\n挂科次数 vs 平均成绩：")
print(df.groupby("failures")["G3"].mean())

# 5. 可视化分析
# =======================

plt.figure()
sns.barplot(x="studytime", y="G3", data=df)
plt.title("Study Time vs Final Grade")
plt.show()

plt.figure()
sns.scatterplot(x="absences", y="G3", data=df)
plt.title("Absences vs Final Grade")
plt.show()


# =======================
# 6. 构建简单预测模型（AI入门）
# =======================

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X = df[["studytime", "failures", "absences"]]
y = df["G3"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

score = model.score(X_test, y_test)

print("\n模型预测准确率 R²：", score)


# =======================
# 7. 保存处理后的数据
# =======================

df.to_csv("cleaned_student_data.csv", index=False)
print("\n已导出清洗后的数据：cleaned_student_data.csv")