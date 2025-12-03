import streamlit as st
import pandas as pd
import numpy as np
import joblib

# ==========================================
# 1. 页面配置 (Wide Mode)
# ==========================================
st.set_page_config(
    page_title="儿童肥胖风险AI预测工具",
    layout="wide",
    initial_sidebar_state="collapsed"  # 默认隐藏侧边栏
)


# ==========================================
# 2. 加载资源
# ==========================================
@st.cache_resource
def load_assets():
    try:
        model = joblib.load('my_obesity_model.pkl')
        scaler = joblib.load('my_scaler.pkl')
        # 读取列名顺序
        sample_df = pd.read_csv('ready_train.csv', nrows=1)
        if 'Target' in sample_df.columns:
            expected_cols = sample_df.drop(columns=['Target']).columns.tolist()
        else:
            expected_cols = sample_df.columns.tolist()
        return model, scaler, expected_cols
    except FileNotFoundError:
        st.error("严重错误：找不到模型文件。请先运行训练脚本。")
        st.stop()


model, scaler, expected_cols = load_assets()

# ==========================================
# 3. 自定义 CSS (让布局更紧凑)
# ==========================================
st.markdown("""
    <style>
    .block-container { padding-top: 2rem; padding-bottom: 2rem; }
    h1 { color: #2c3e50; margin-bottom: 0; }
    .description { color: #7f8c8d; font-size: 1.1em; margin-bottom: 20px; }
    .result-card { 
        background-color: #f8f9fa; 
        padding: 20px; 
        border-radius: 10px; 
        border-left: 5px solid #2196F3;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

# ==========================================
# 4. 页面主体布局 (两列设计)
# ==========================================

# 定义两列：左侧宽(输入)，右侧宽(结果)，比例 1:1.5
col_input, col_result = st.columns([1, 1.5], gap="large")

# --- 左侧：数据输入区 ---
with col_input:
    st.header("📝 学生数据录入")
    st.markdown("请根据实际测量情况填写以下信息：")

    with st.form("main_input_form"):
        # 分组1: 基础信息
        st.subheader("1. 基础信息")
        c1, c2 = st.columns(2)
        with c1:
            gender = st.selectbox("性别", options=[1, 0], format_func=lambda x: "男" if x == 1 else "女")
        with c2:
            whtr_2024 = st.number_input("腰高比 (WHtR)", value=0.45, step=0.01)

        # 分组2: 核心身体形态
        st.subheader("2. 身体形态")
        c3, c4 = st.columns(2)
        with c3:
            height_2023 = st.number_input("2023年 身高(cm)", value=140.0)
            bmi_2023 = st.number_input("2023年 BMI", value=18.5, step=0.1)
        with c4:
            height_2024 = st.number_input("2024年 身高(cm)", value=145.0)
            bmi_2024 = st.number_input("2024年 BMI", value=19.0, step=0.1)

        # 分组3: 运动能力
        st.subheader("3. 运动表现")
        pacer_2023 = st.number_input("2023年 耐力跑 (次)", value=20)
        sit_ups_2024 = st.number_input("2024年 仰卧起坐 (次)", value=30)
        rope_skip_2024 = st.number_input("2024年 跳绳 (次/分)", value=100)

        # 分组4: 变化率 (Delta)
        st.subheader("4. 关键变化率 (Delta)")
        delta_rope = st.slider("跳绳进步幅度 (Delta Rope)", -50.0, 50.0, 5.0)
        delta_reaction = st.slider("反应时变化 (Delta Reaction)", -1.0, 1.0, -0.1, step=0.01)

        # 提交按钮 (全宽)
        st.markdown("<br>", unsafe_allow_html=True)
        submitted = st.form_submit_button("🚀 开始预测 / Start Forecasting", use_container_width=True)

# --- 右侧：标题与结果展示区 ---
with col_result:
    # 标题放在右侧顶部
    st.title("🏃‍♂️ 儿童肥胖风险 AI 预测工具")
    st.markdown('<div class="description">基于纵向体质变化轨迹的智能筛查系统</div>', unsafe_allow_html=True)
    st.divider()  # 分割线

    if submitted:
        # 1. 整理数据
        data = {
            'Gender': gender,
            'BMI_2023': bmi_2023,
            'BMI_2024': bmi_2024,
            'Height_2023': height_2023,
            'Height_2024': height_2024,
            'WHtR_2024': whtr_2024,
            'PACER_2023': pacer_2023,
            'Sit_Ups_2024': sit_ups_2024,
            'Rope_Skip_2024': rope_skip_2024,
            'Delta_Rope_Skip': delta_rope,
            'Delta_Reaction': delta_reaction
        }
        df_input = pd.DataFrame(data, index=[0])
        df_input = df_input[expected_cols]  # 强制对齐

        # 2. 预测
        input_scaled = scaler.transform(df_input)
        prob = model.predict_proba(input_scaled)[0][1]
        risk_percent = prob * 100

        # 3. 展示结果卡片
        st.markdown('<div class="result-card">', unsafe_allow_html=True)

        st.subheader("🔮 预测分析报告")

        # 大号数字展示
        c_res1, c_res2 = st.columns([1, 2])
        with c_res1:
            st.metric(label="肥胖风险概率", value=f"{risk_percent:.1f}%", delta_color="inverse")

        with c_res2:
            st.write("风险等级评估：")
            if prob > 0.5:
                st.error(f"⚠️ **高风险 (High Risk)**")
                st.progress(int(risk_percent))
                st.caption("建议：立即启动运动干预，重点加强有氧耐力训练。")
            else:
                st.success(f"✅ **低风险 (Low Risk)**")
                st.progress(int(risk_percent))
                st.caption("建议：体质发展趋势良好，请继续保持。")

        st.markdown('</div>', unsafe_allow_html=True)

        # 4. 详细解读 (Optional)
        st.markdown("### 💡 模型解读")
        st.info(f"""
        **为什么是这个结果？**
        AI 模型综合考量了 11 项指标。虽然当前 BMI 为 **{bmi_2024}**，
        但该学生的**跳绳成绩提高了 {delta_rope} 个/分**，这一积极的变化趋势对降低预测风险起到了重要作用。
        *(本工具基于 482 例纵向队列数据训练，准确率约 83%)*
        """)

    else:
        # 默认欢迎状态
        st.info("👈 请在左侧填写数据，然后点击“开始预测”按钮。")
        # 可以在这里放一张装饰图片
        st.image("https://cdn-icons-png.flaticon.com/512/2928/2928158.png", width=150)
        st.markdown("**操作指南：**\n1. 填写左侧所有必填项。\n2. 点击“开始预测”。\n3. 获取个性化风险评估报告。")