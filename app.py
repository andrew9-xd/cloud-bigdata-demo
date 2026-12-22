import base64
import io
import os
import random
import threading
from datetime import datetime

# 必須在匯入 matplotlib 前設定，避免 Docker 無桌面環境報錯與權限問題
os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import requests
from flask import Flask, render_template, request

# 設定 Matplotlib 中文字型（Dockerfile 已安裝 fonts-wqy-zenhei）
plt.rcParams["font.sans-serif"] = ["WenQuanYi Zen Hei", "Microsoft JhengHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

app = Flask(__name__)

# ---- 雲端資料庫設定（透過環境變數 / HF Secrets 傳入）----
SUPABASE_URL = os.environ.get("SUPABASE_URL", "").rstrip("/")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY", "")
USE_SUPABASE = bool(SUPABASE_URL and SUPABASE_KEY)

# 本機測試用的暫存備援（未設定 Supabase 環境變數時啟用）
LOCAL_RESTAURANTS = ["水餃", "雞腿飯", "牛肉麵", "滷肉飯", "拉麵"]
LOCAL_LOGS = []

# 資料集路徑與 ML 結果快取（避免每次切換分頁都重跑訓練）
DEFAULT_CSV_PATH = os.path.join("data", "Ecommerce_Customers.csv")
UPLOADED_CSV_PATH = "/tmp/uploaded_customers.csv"
ML_CACHE = {
    "result": None,
    "error": None,
    "max_depth": 5,
    "train_ratio": 0.7,
    "csv_name": "Ecommerce_Customers.csv",
}

# ---- PySpark 單例鎖（整個容器共用同一個 SparkSession）----
_spark = None
_spark_lock = threading.Lock()


def get_spark():
    global _spark
    if _spark is None:
        with _spark_lock:
            if _spark is None:
                from pyspark.sql import SparkSession

                _spark = (
                    SparkSession.builder.appName("CloudBigDataDemo")
                    .master("local[*]")
                    .config("spark.ui.enabled", "false")
                    .config("spark.driver.memory", "2g")
                    .config("spark.sql.shuffle.partitions", "4")
                    .getOrCreate()
                )
    return _spark

def supabase_headers():
    headers = {
        "apikey": SUPABASE_KEY,
        "Content-Type": "application/json",
    }
    if not SUPABASE_KEY.startswith("sb_"):
        headers["Authorization"] = f"Bearer {SUPABASE_KEY}"
    return headers


def fetch_restaurants():
    if USE_SUPABASE:
        resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/restaurants?select=name&order=id.asc",
            headers=supabase_headers(),
            timeout=10,
        )
        resp.raise_for_status()
        return [row["name"] for row in resp.json()]
    return list(LOCAL_RESTAURANTS)


def add_restaurant(name):
    if USE_SUPABASE:
        resp = requests.post(
            f"{SUPABASE_URL}/rest/v1/restaurants",
            headers={**supabase_headers(), "Prefer": "return=representation"},
            json={"name": name},
            timeout=10,
        )
        if resp.status_code == 409:
            return False
        resp.raise_for_status()
        return True
    if name in LOCAL_RESTAURANTS:
        return False
    LOCAL_RESTAURANTS.append(name)
    return True


def log_meal_action(food_name, action_type):
    if USE_SUPABASE:
        resp = requests.post(
            f"{SUPABASE_URL}/rest/v1/meal_logs",
            headers=supabase_headers(),
            json={"food_name": food_name, "action_type": action_type},
            timeout=10,
        )
        resp.raise_for_status()
    else:
        LOCAL_LOGS.insert(
            0,
            {
                "food_name": food_name,
                "action_type": action_type,
                "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            },
        )


def fetch_logs(limit=1000):
    if USE_SUPABASE:
        resp = requests.get(
            f"{SUPABASE_URL}/rest/v1/meal_logs?select=food_name,action_type,created_at&order=created_at.desc&limit={limit}",
            headers=supabase_headers(),
            timeout=10,
        )
        resp.raise_for_status()
        return resp.json()
    return list(LOCAL_LOGS[:limit])


def fig_to_base64(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=120, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return base64.b64encode(buf.read()).decode("utf-8")


def run_spark_wordcount(logs):
    if not logs:
        return [], None

    food_names = [row["food_name"] for row in logs if row.get("food_name")]
    if not food_names:
        return [], None

    spark = get_spark()
    rdd = spark.sparkContext.parallelize(food_names)
    counts = (
        rdd.map(lambda name: (name, 1))
        .reduceByKey(lambda a, b: a + b)
        .collect()
    )
    counts.sort(key=lambda x: (-x[1], x[0]))

    total = sum(c for _, c in counts)
    table_data = [(name, c, round(c / total * 100, 1)) for name, c in counts]

    # 繪製水平長條圖（取前 10 名）
    top_items = counts[:10][::-1]
    labels = [x[0] for x in top_items]
    values = [x[1] for x in top_items]

    fig, ax = plt.subplots(figsize=(8, max(3.5, len(labels) * 0.55)))
    bars = ax.barh(labels, values, color="#2563eb", edgecolor="none")
    ax.set_title("PySpark WordCount：熱門餐點排行 (Top 10)", fontsize=13, fontweight="bold")
    ax.set_xlabel("出現次數（抽籤 + 新增）")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    ax.set_xlim(0, max(values) * 1.2)
    for bar, val in zip(bars, values):
        ax.text(val + max(values) * 0.02, bar.get_y() + bar.get_height() / 2, str(val), va="center", fontsize=10)

    chart_b64 = fig_to_base64(fig)
    return table_data, chart_b64


def run_ml_pipeline(csv_path, max_depth=5, train_ratio=0.7):
    from pyspark.ml.evaluation import RegressionEvaluator
    from pyspark.ml.feature import VectorAssembler
    from pyspark.ml.regression import DecisionTreeRegressor, LinearRegression

    spark = get_spark()
    df = spark.read.csv(csv_path, header=True, inferSchema=True)

    # 將欄位名稱中的小數點替換為底線，避免 Spark SQL 解析異常
    for col_name in df.columns:
        if "." in col_name:
            df = df.withColumnRenamed(col_name, col_name.replace(".", "_"))

    numeric_cols = [
        name
        for name, dtype in df.dtypes
        if dtype in ("int", "bigint", "double", "float")
    ]
    if len(numeric_cols) < 2:
        raise ValueError("CSV 至少需要 2 個數值欄位（特徵 + 預測目標）。")

    if "Yearly Amount Spent" in numeric_cols:
        label_col = "Yearly Amount Spent"
    else:
        label_col = numeric_cols[-1]

    feature_cols = [c for c in numeric_cols if c != label_col]
    df_clean = df.select(feature_cols + [label_col]).dropna()

    assembler = VectorAssembler(inputCols=feature_cols, outputCol="features")
    data = assembler.transform(df_clean).select("features", label_col)

    train_data, test_data = data.randomSplit([train_ratio, 1.0 - train_ratio], seed=42)
    train_count = train_data.count()
    test_count = test_data.count()

    eval_r2 = RegressionEvaluator(labelCol=label_col, predictionCol="prediction", metricName="r2")
    eval_rmse = RegressionEvaluator(labelCol=label_col, predictionCol="prediction", metricName="rmse")

    # 1. Multiple Linear Regression
    lr = LinearRegression(featuresCol="features", labelCol=label_col)
    lr_model = lr.fit(train_data)
    lr_pred = lr_model.transform(test_data)
    lr_r2 = eval_r2.evaluate(lr_pred)
    lr_rmse = eval_rmse.evaluate(lr_pred)
    lr_pdf = lr_pred.select(label_col, "prediction").toPandas()

    # 2. Decision Tree Regressor
    dt = DecisionTreeRegressor(featuresCol="features", labelCol=label_col, maxDepth=max_depth)
    dt_model = dt.fit(train_data)
    dt_pred = dt_model.transform(test_data)
    dt_r2 = eval_r2.evaluate(dt_pred)
    dt_rmse = eval_rmse.evaluate(dt_pred)
    dt_pdf = dt_pred.select(label_col, "prediction").toPandas()

    # 繪製實際值 vs 預測值散佈圖（對照 AWS HW3 圖表風格）
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    min_val = min(lr_pdf[label_col].min(), dt_pdf[label_col].min())
    max_val = max(lr_pdf[label_col].max(), dt_pdf[label_col].max())

    axes[0].scatter(lr_pdf[label_col], lr_pdf["prediction"], color="#2563eb", alpha=0.65, label="預測點")
    axes[0].plot([min_val, max_val], [min_val, max_val], color="#dc2626", linestyle="--", linewidth=1.8, label="理想基準線 (y=x)")
    axes[0].set_title(f"多元線性迴歸 (MLR)\nR² = {lr_r2:.4f} | RMSE = {lr_rmse:.2f}", fontsize=12, fontweight="bold")
    axes[0].set_xlabel(f"實際值 ({label_col})")
    axes[0].set_ylabel("預測值")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].scatter(dt_pdf[label_col], dt_pdf["prediction"], color="#16a34a", alpha=0.65, label="預測點")
    axes[1].plot([min_val, max_val], [min_val, max_val], color="#dc2626", linestyle="--", linewidth=1.8, label="理想基準線 (y=x)")
    axes[1].set_title(f"決策樹迴歸 (DT, maxDepth={max_depth})\nR² = {dt_r2:.4f} | RMSE = {dt_rmse:.2f}", fontsize=12, fontweight="bold")
    axes[1].set_xlabel(f"實際值 ({label_col})")
    axes[1].set_ylabel("預測值")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.tight_layout()
    chart_b64 = fig_to_base64(fig)

    return {
        "label_col": label_col,
        "feature_cols": feature_cols,
        "total_rows": train_count + test_count,
        "train_count": train_count,
        "test_count": test_count,
        "lr_r2": round(lr_r2, 4),
        "lr_rmse": round(lr_rmse, 2),
        "dt_r2": round(dt_r2, 4),
        "dt_rmse": round(dt_rmse, 2),
        "chart": chart_b64,
    }


@app.route("/", methods=["GET", "POST"])
def index():
    selected_food = None
    message = None
    message_type = "info"

    try:
        restaurants = fetch_restaurants()
        if request.method == "POST":
            action = request.form.get("action")
            if action == "pick":
                if not restaurants:
                    message = "目前清單為空，請先新增餐點。"
                    message_type = "error"
                else:
                    selected_food = random.choice(restaurants)
                    log_meal_action(selected_food, "pick")
                    message = f"已抽中「{selected_food}」，並同步寫入雲端紀錄！"
                    message_type = "success"
            elif action == "add":
                new_food = request.form.get("food_name", "").strip()
                if not new_food:
                    message = "請輸入有效的餐點名稱。"
                    message_type = "error"
                elif new_food in restaurants:
                    message = f"「{new_food}」已經在清單中囉！"
                    message_type = "error"
                else:
                    inserted = add_restaurant(new_food)
                    if inserted:
                        log_meal_action(new_food, "add")
                        restaurants.append(new_food)
                        message = f"已成功新增「{new_food}」至雲端清單！"
                        message_type = "success"
                    else:
                        message = f"「{new_food}」已經在清單中囉！"
                        message_type = "error"
        logs = fetch_logs(limit=1000)
        total_logs = len(logs)
    except Exception as exc:
        restaurants = []
        total_logs = 0
        message = f"雲端資料庫連線異常：{exc}"
        message_type = "error"

    return render_template(
        "index.html",
        active_tab="eat",
        cloud_connected=USE_SUPABASE,
        restaurants=restaurants,
        selected_food=selected_food,
        message=message,
        message_type=message_type,
        total_logs=total_logs,
    )


@app.route("/stats")
def stats():
    error = None
    word_counts = []
    stats_chart = None
    recent_logs = []
    total_logs = 0

    try:
        logs = fetch_logs(limit=1000)
        total_logs = len(logs)
        recent_logs = logs[:15]
        word_counts, stats_chart = run_spark_wordcount(logs)
    except Exception as exc:
        error = f"執行 PySpark WordCount 時發生錯誤：{exc}"

    return render_template(
        "index.html",
        active_tab="stats",
        cloud_connected=USE_SUPABASE,
        total_logs=total_logs,
        word_counts=word_counts,
        stats_chart=stats_chart,
        recent_logs=recent_logs,
        error=error,
    )


@app.route("/ml", methods=["GET", "POST"])
def ml():
    has_default_csv = (
        os.path.exists(DEFAULT_CSV_PATH) and os.path.getsize(DEFAULT_CSV_PATH) > 0
    )
    try:
        total_logs = len(fetch_logs(limit=1000))
    except Exception:
        total_logs = 0

    if request.method == "POST":
        try:
            max_depth = int(request.form.get("max_depth", 5))
            max_depth = max(1, min(20, max_depth))
        except ValueError:
            max_depth = 5

        try:
            train_ratio = float(request.form.get("train_ratio", 0.7))
            train_ratio = max(0.5, min(0.9, train_ratio))
        except ValueError:
            train_ratio = 0.7

        uploaded_file = request.files.get("dataset")
        if uploaded_file and uploaded_file.filename:
            uploaded_file.save(UPLOADED_CSV_PATH)
            csv_path = UPLOADED_CSV_PATH
            csv_name = uploaded_file.filename
        elif os.path.exists(UPLOADED_CSV_PATH) and request.form.get("use_default") != "1":
            csv_path = UPLOADED_CSV_PATH
            csv_name = ML_CACHE.get("csv_name", "uploaded.csv")
        elif has_default_csv:
            csv_path = DEFAULT_CSV_PATH
            csv_name = "Ecommerce_Customers.csv"
        else:
            ML_CACHE["result"] = None
            ML_CACHE["error"] = "找不到有效的預設 Ecommerce_Customers.csv，請先使用下方欄位上傳 CSV 檔案。"
            return render_template(
                "index.html",
                active_tab="ml",
                cloud_connected=USE_SUPABASE,
                total_logs=total_logs,
                ml_result=None,
                ml_error=ML_CACHE["error"],
                max_depth=max_depth,
                train_ratio=train_ratio,
                csv_name=ML_CACHE["csv_name"],
                has_default_csv=has_default_csv,
            )

        try:
            ML_CACHE["result"] = run_ml_pipeline(csv_path, max_depth=max_depth, train_ratio=train_ratio)
            ML_CACHE["error"] = None
            ML_CACHE["max_depth"] = max_depth
            ML_CACHE["train_ratio"] = train_ratio
            ML_CACHE["csv_name"] = csv_name
        except Exception as exc:
            ML_CACHE["result"] = None
            ML_CACHE["error"] = f"模型訓練失敗：{exc}"

    return render_template(
        "index.html",
        active_tab="ml",
        cloud_connected=USE_SUPABASE,
        total_logs=total_logs,
        ml_result=ML_CACHE["result"],
        ml_error=ML_CACHE["error"],
        max_depth=ML_CACHE["max_depth"],
        train_ratio=ML_CACHE["train_ratio"],
        csv_name=ML_CACHE["csv_name"],
        has_default_csv=has_default_csv,
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 7860)), debug=False)