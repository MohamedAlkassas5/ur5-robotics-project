import os
from PIL import Image as PILImage
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image,
                                Table, TableStyle, KeepTogether)

ROOT = r"D:\robotic"
FIG = os.path.join(ROOT, "figures")
OUT = os.path.join(ROOT, "UR5_Kinematics_Report.pdf")

NAVY = colors.HexColor("#0b2545")
ACC = colors.HexColor("#13838f")
LIGHT = colors.HexColor("#eef4f7")

ss = getSampleStyleSheet()
body = ParagraphStyle("body", parent=ss["Normal"], fontName="Helvetica", fontSize=10.3,
                      leading=14.5, alignment=TA_JUSTIFY, spaceAfter=6)
bullet = ParagraphStyle("bullet", parent=body, leftIndent=14, bulletIndent=4, spaceAfter=3)
h1 = ParagraphStyle("h1", parent=ss["Heading1"], fontName="Helvetica-Bold", fontSize=15,
                    textColor=NAVY, spaceBefore=6, spaceAfter=8)
h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontName="Helvetica-Bold", fontSize=12,
                    textColor=ACC, spaceBefore=8, spaceAfter=5)
cap = ParagraphStyle("cap", parent=body, fontSize=8.8, leading=11, alignment=TA_CENTER,
                     textColor=colors.HexColor("#444444"), spaceAfter=10)
eq = ParagraphStyle("eq", parent=body, fontName="Courier", fontSize=9.3, leading=13,
                    alignment=0, leftIndent=18, backColor=LIGHT, borderPadding=5,
                    spaceBefore=4, spaceAfter=10)
cell = ParagraphStyle("cell", parent=body, fontSize=8.8, leading=11, alignment=0, spaceAfter=0)
cellb = ParagraphStyle("cellb", parent=cell, fontName="Helvetica-Bold", textColor=colors.white)

W = A4[0] - 4.4 * cm
fig_n = [0]
tab_n = [0]


def P(t, s=body):
    return Paragraph(t, s)


def bullets(items):
    return [Paragraph(i, bullet, bulletText="\u2022") for i in items]


def fig(name, caption, width=0.9):
    path = os.path.join(FIG, name)
    w, h = PILImage.open(path).size
    tw = W * width
    th = tw * h / w
    max_h = 11.5 * cm
    if th > max_h:
        th = max_h
        tw = th * w / h
    fig_n[0] += 1
    return KeepTogether([Image(path, tw, th), P(f"<b>Figure {fig_n[0]}.</b> {caption}", cap)])


def table(rows, widths, caption=None):
    data = [[P(str(c), cellb) for c in rows[0]]] + \
           [[P(str(c), cell) for c in r] for r in rows[1:]]
    t = Table(data, colWidths=[w * W for w in widths], repeatRows=1)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT]),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#b8c4cc")),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    out = [t]
    if caption:
        tab_n[0] += 1
        out.append(Spacer(1, 3))
        out.append(P(f"<b>Table {tab_n[0]}.</b> {caption}", cap))
    return KeepTogether(out)


def on_page(c, doc):
    if doc.page == 1:
        return
    c.saveState()
    c.setStrokeColor(ACC)
    c.setLineWidth(0.6)
    c.line(2.2 * cm, A4[1] - 1.5 * cm, A4[0] - 2.2 * cm, A4[1] - 1.5 * cm)
    c.setFont("Helvetica", 8)
    c.setFillColor(colors.HexColor("#555555"))
    c.drawString(2.2 * cm, A4[1] - 1.3 * cm, "Kinematic Analysis of the UR5 6-DOF Robotic Arm")
    c.drawRightString(A4[0] - 2.2 * cm, A4[1] - 1.3 * cm, "Intelligent Autonomous Robotics")
    c.drawCentredString(A4[0] / 2, 1.2 * cm, str(doc.page))
    c.restoreState()


s = []

# ---------------- Cover ----------------
s += [Spacer(1, 2.2 * cm),
      P("Al Ryada University for Science and Technology", ParagraphStyle("u", parent=body, alignment=TA_CENTER, fontSize=12, textColor=NAVY)),
      P("Intelligent Autonomous Robotics", ParagraphStyle("c", parent=body, alignment=TA_CENTER, fontSize=11)),
      Spacer(1, 2 * cm),
      P("Kinematic Analysis of the UR5<br/>6-DOF Robotic Arm",
        ParagraphStyle("t", parent=h1, fontSize=26, leading=32, alignment=TA_CENTER)),
      Spacer(1, 0.4 * cm),
      P("Data Analysis, Forward &amp; Inverse Kinematics (DH, Algebraic, Geometric, Jacobian),<br/>"
        "Visualization, Machine-Learning Comparison and Evaluation",
        ParagraphStyle("st", parent=body, alignment=TA_CENTER, fontSize=11.5, leading=16, textColor=ACC)),
      Spacer(1, 1.2 * cm)]
w, h = PILImage.open(os.path.join(FIG, "03_arm_configurations.png")).size
s += [Image(os.path.join(FIG, "03_arm_configurations.png"), W * 0.8, W * 0.8 * h / w), Spacer(1, 1.2 * cm)]
info = Table([["Course", "Intelligent Autonomous Robotics"],
              ["Instructor", "Eng. Noha"],
              ["Team members", "Ahmed Mosaad Yehia  -  ID 2301043"],
              ["", "Mohamed Ahmed Alkassas  -  ID 2301327"],
              ["", "Ahmed Atef Elpery  -  ID 2301019"],
              ["Source code", P('<link href="https://github.com/MohamedAlkassas5/ur5-robotics-project" color="#13838f">https://github.com/MohamedAlkassas5/ur5-robotics-project</link>', ParagraphStyle("lnk", parent=body, fontSize=9, alignment=0, spaceAfter=0))]],
             colWidths=[4 * cm, 10.5 * cm])
info.setStyle(TableStyle([("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                          ("FONTSIZE", (0, 0), (-1, -1), 10.5),
                          ("TEXTCOLOR", (0, 0), (0, -1), NAVY),
                          ("BOTTOMPADDING", (0, 0), (-1, -1), 7)]))
s += [info, PageBreak()]

# ---------------- Contents ----------------
s += [P("Contents", h1)]
toc = ["1. Introduction", "2. Dataset Description", "3. Robot Type and Degrees of Freedom",
       "4. Data Analysis (Preprocessing, Statistics, Visualization)",
       "5. Forward Kinematics (DH, Algebraic, Geometric)",
       "6. Inverse Kinematics (Analytical and Jacobian)",
       "7. Machine-Learning Comparison", "8. Visualization and GUI",
       "9. Evaluation, Limitations and Conclusion", "References",
       "Appendix: Source Code Structure"]
s += [P(t, ParagraphStyle("toc", parent=body, fontSize=11, leading=18)) for t in toc]
s += [Spacer(1, 0.8 * cm), P("Summary of key results", h2)]
s += [table([["Task", "Method", "Mean error", "Max error"],
             ["Forward kinematics", "DH = Algebraic = Geometric", "1.61 mm", "4.87 mm"],
             ["Inverse kinematics", "Analytical (closed form)", "&lt; 1e-9 mm", "&lt; 1e-7 mm"],
             ["Inverse kinematics", "Jacobian DLS (tracking)", "0.019 mm", "0.85 mm"],
             ["FK learned from data", "Deep neural network", "48.1 mm", "189.7 mm"]],
            [0.28, 0.34, 0.19, 0.19],
            "Headline results. FK errors are measured against the (noisy) sensor readings, "
            "so 1.6 mm is essentially the sensor noise level.")]
s += [PageBreak()]

# ---------------- 1 Introduction ----------------
s += [P("1. Introduction", h1),
      P("Kinematics is the study of robot motion without considering the forces that cause it. "
        "For a serial manipulator, two problems are central. <b>Forward kinematics (FK)</b> computes "
        "the position and orientation of the end-effector from the joint angles. <b>Inverse "
        "kinematics (IK)</b> computes the joint angles that place the end-effector at a desired pose. "
        "FK always has a unique answer; IK can have several solutions, or none, and needs more care."),
      P("This project studies the <b>Universal Robots UR5</b>, a 6-DOF collaborative industrial arm. "
        "It covers the whole pipeline the assignment requires:"),
      *bullets(["Building and cleaning a dataset of joint angles and end-effector poses.",
                "Statistical analysis and visualization of the data.",
                "FK derived in three independent ways (DH matrices, algebraic closed form, geometric).",
                "IK solved analytically (up to 8 solutions) and numerically with the Jacobian.",
                "A comparison between the analytical model and machine-learning models that learn FK from data.",
                "Evaluation against reference data, plus an interactive GUI."]),
      P("The work is split into seven Jupyter notebooks, one per step, plus a shared Python module "
        "<font face='Courier'>robot_kinematics.py</font> and a Streamlit application "
        "<font face='Courier'>app.py</font>.")]

# ---------------- 2 Dataset ----------------
s += [P("2. Dataset Description", h1),
      P("The dataset contains time-stamped joint angles of a UR5 arm together with the measured "
        "end-effector pose. It was generated in <font face='Courier'>00_dataset_generation.ipynb</font> "
        "from the official UR5 DH parameters, then corrupted the way real logged robot data is:"),
      *bullets(["<b>150 trajectories</b> sampled at 10 Hz. Each trajectory moves smoothly "
                "(cosine interpolation) through 5 random waypoints inside the joint limits.",
                "<b>Sensor noise:</b> about 1 mm on the end-effector position, 0.002 rad on orientation, "
                "and small encoder noise on the joints.",
                "<b>Data-quality problems injected on purpose:</b> 300 duplicate rows, 170 tracker "
                "glitches (position jumps), 60 encoder glitches, and 220 missing values "
                "(empty cells and the string \"?\")."]),
      P("This gives <b>27,300 raw rows</b>. Because the true kinematics are known, every FK and IK "
        "result can be checked exactly. The column layout matches a real robot log, so a recorded "
        "dataset with the same columns can replace it without changing any code."),
      table([["Column", "Unit", "Description"],
             ["time", "s", "Time stamp inside the trajectory"],
             ["trajectory_id", "-", "Trajectory index (0-149)"],
             ["q1 ... q6", "rad", "Joint angles: base, shoulder, elbow, wrist 1, wrist 2, wrist 3"],
             ["x, y, z", "m", "Measured end-effector position in the base frame"],
             ["roll, pitch, yaw", "rad", "Measured end-effector orientation (ZYX Euler angles)"]],
            [0.25, 0.12, 0.63], "Dataset columns.")]

# ---------------- 3 Robot ----------------
s += [P("3. Robot Type and Degrees of Freedom", h1),
      P("The UR5 is a <b>serial articulated manipulator with six revolute joints (6-DOF)</b>, "
        "with a 5 kg payload and about 850 mm reach. Six DOF is the minimum that lets the "
        "end-effector reach any position (3 DOF) with any orientation (3 DOF) inside the workspace. "
        "Joints 2, 3 and 4 have parallel axes; this is what makes a closed-form IK possible. "
        "The wrist is <i>not</i> spherical (the three wrist axes do not meet at one point), so the "
        "classic position/orientation decoupling does not apply directly."),
      table([["Joint i", "theta_i", "d_i (m)", "a_i (m)", "alpha_i (rad)", "Name"],
             ["1", "q1", "0.089159", "0", "pi/2", "Base"],
             ["2", "q2", "0", "-0.425", "0", "Shoulder"],
             ["3", "q3", "0", "-0.39225", "0", "Elbow"],
             ["4", "q4", "0.10915", "0", "pi/2", "Wrist 1"],
             ["5", "q5", "0.09465", "0", "-pi/2", "Wrist 2"],
             ["6", "q6", "0.0823", "0", "0", "Wrist 3"]],
            [0.12, 0.12, 0.17, 0.17, 0.18, 0.24],
            "Standard Denavit-Hartenberg parameters of the UR5 (Universal Robots).")]

# ---------------- 4 Data analysis ----------------
s += [P("4. Data Analysis", h1),
      P("4.1 Exploration", h2),
      P("In <font face='Courier'>01_data_exploration.ipynb</font> the data is inspected with "
        "<font face='Courier'>head()</font>, <font face='Courier'>info()</font>, "
        "<font face='Courier'>describe()</font> and <font face='Courier'>shape</font>, and "
        "missing values (NaN and \"?\") are counted. The joint angles are plotted in degrees to "
        "show their distribution."),
      fig("01_joint_boxplot.png", "Distribution of the six joint angles in degrees (raw data)."),
      fig("01_trajectory0_joints.png", "Joint angles over time for trajectory 0: smooth motion "
          "between waypoints.", 0.85),
      fig("01_ee_positions_3d.png", "Measured end-effector positions in 3D. They fill the "
          "spherical-shell workspace of the arm.", 0.6),
      fig("01_correlation.png", "Correlation heatmap. The joint angles are almost independent; "
          "x, y, z depend non-linearly on several joints at once.", 0.6),
      P("4.2 Preprocessing and cleaning", h2),
      P("<font face='Courier'>02_data_cleaning.ipynb</font> applies these steps in order:"),
      *bullets(["Remove duplicate rows.",
                "Replace \"?\" with NaN, convert the columns to numbers, and drop rows with missing values.",
                "Remove outliers with the IQR rule (values outside [Q1 - 1.5 IQR, Q3 + 1.5 IQR]).",
                "Check the joint limits (each joint must stay within +/- 2 pi).",
                "<b>Physics-based check:</b> compute FK from the joints and compare it with the measured "
                "position. Rows with a residual above 20 mm are rejected."]),
      P("The last step matters. IQR only catches values that are extreme on their own; a tracker "
        "glitch that stays inside the normal range passes IQR but breaks the link between joints "
        "and pose. The FK residual check found <b>91</b> such rows that IQR missed (IQR removed 330). "
        "In total 929 rows (3.4%) were removed, leaving <b>26,371 clean rows</b>."),
      fig("02_after_cleaning_boxplot.png", "Joint distributions after cleaning.")]

# ---------------- 5 FK ----------------
s += [PageBreak(), P("5. Forward Kinematics", h1),
      P("5.1 Denavit-Hartenberg method", h2),
      P("Each link is described by a homogeneous transform built from the DH parameters in Table 3:"),
      P("A_i = Rot_z(theta_i) . Trans_z(d_i) . Trans_x(a_i) . Rot_x(alpha_i)<br/><br/>"
        "    | cos(th)  -sin(th)cos(al)   sin(th)sin(al)   a cos(th) |<br/>"
        "A_i=| sin(th)   cos(th)cos(al)  -cos(th)sin(al)   a sin(th) |<br/>"
        "    |   0         sin(al)          cos(al)            d     |<br/>"
        "    |   0           0                0                1     |<br/><br/>"
        "T_06 = A_1 A_2 A_3 A_4 A_5 A_6", eq),
      P("The last column of T_06 gives the end-effector position, and the upper-left 3x3 block "
        "gives its rotation, which is converted to roll-pitch-yaw angles. Multiplying the "
        "intermediate products also gives the position of every joint, which is used to draw the arm."),
      P("5.2 Algebraic method", h2),
      P("The same product is expanded symbolically with SymPy and simplified with "
        "<font face='Courier'>trigsimp</font>. Using the shorthand q_234 = q2 + q3 + q4, the "
        "position reduces to closed-form expressions such as:"),
      P("x = c1 (a2 c2 + a3 c23 + d5 s234 - d6 s5 c234) + s1 (d4 + d6 c5)<br/>"
        "y = s1 (a2 c2 + a3 c23 + d5 s234 - d6 s5 c234) - c1 (d4 + d6 c5)<br/>"
        "z = d1 + a2 s2 + a3 s23 - d5 c234 - d6 s5 s234<br/><br/>"
        "(ci = cos qi, si = sin qi, c23 = cos(q2+q3), s234 = sin(q2+q3+q4), ...)",
        eq),
      P("The expressions are then turned into fast NumPy functions with "
        "<font face='Courier'>lambdify</font>."),
      P("5.3 Geometric method", h2),
      P("Joints 2, 3 and 4 move the arm in one vertical plane that is rotated by q1. Inside that "
        "plane the reach r = a2 c2 + a3 c23 + d5 s234 - d6 s5 c234 and the height h = z are found "
        "with plain trigonometry. "
        "The wrist adds a sideways offset s = d4 + d6 cos(q5), perpendicular to the plane. The position is then:"),
      P("x = r cos(q1) + s sin(q1)<br/>y = r sin(q1) - s cos(q1)<br/>z = h", eq),
      P("5.4 Verification", h2),
      P("On the whole dataset the three methods agree to about <b>4e-16 m</b>, which is machine "
        "precision. Against the measured positions the error is "
        "<b>1.61 mm mean, 4.87 mm max, RMSE 1.75 mm</b>, and the orientation error is 0.18 degrees "
        "on average. These numbers match the 1 mm per-axis sensor noise, so the model itself "
        "has no systematic error. At the home pose (all joints at 0) FK gives "
        "(-0.817, -0.191, -0.006) m, which matches the UR5 datasheet geometry "
        "(a2 + a3 = 0.817 m, d4 + d6 = 0.191 m)."),
      fig("03_fk_vs_measured.png", "FK prediction against measured position for x, y and z."),
      fig("03_fk_error_hist.png", "Distribution of the FK position error. It is centred around "
          "1.6 mm, as expected for 1 mm Gaussian noise per axis.", 0.75)]

# ---------------- 6 IK ----------------
s += [PageBreak(), P("6. Inverse Kinematics", h1),
      P("6.1 Analytical solution (geometric + algebraic)", h2),
      P("The closed-form solution follows Hawkins (2013). The solve order is:"),
      *bullets(["<b>q1</b> from the position of frame 5. Gives 2 solutions (shoulder left / right).",
                "<b>q5</b> from the end-effector position projected on the q1 direction. "
                "Gives 2 solutions (wrist up / down).",
                "<b>q6</b> from the orientation. Undefined when sin(q5) = 0 (wrist singularity).",
                "<b>q3</b> from the law of cosines in the plane of joints 2-4. "
                "Gives 2 solutions (elbow up / down).",
                "<b>q2</b>, then <b>q4</b> = q_234 - q2 - q3."]),
      P("This gives up to 2 x 2 x 2 = <b>8 solutions</b> for one pose. The solution closest to the "
        "current configuration is chosen. On 500 random reachable poses the solver never failed. "
        "Applied to 1000 noisy measured poses it succeeded on 98% (the 2% failures are poses that "
        "noise pushed just outside the reachable set). The error was below 1e-9 mm and the solver "
        "took about 1.5 ms per pose. The round-trip test FK(IK(T)) = T recovered the original "
        "joint angles in 100% of cases."),
      fig("04_ik_8_solutions.png", "All eight analytical IK solutions for one target pose. "
          "Every configuration places the end-effector at exactly the same pose."),
      P("6.2 Jacobian method (numerical)", h2),
      P("The geometric Jacobian J(q) (6x6) relates joint velocities to end-effector linear and "
        "angular velocity. For a revolute joint i:"),
      P("J_v,i = z_(i-1) x (p_e - p_(i-1))      J_w,i = z_(i-1)", eq),
      P("The analytical Jacobian was checked against finite differences; the difference was "
        "about 4e-11. IK is solved iteratively with <b>Damped Least Squares</b> "
        "(Levenberg-Marquardt), which stays stable near singularities:"),
      P("dq = J^T (J J^T + lambda^2 I)^-1 . e        q <- q + dq", eq),
      P("Here e is the pose error (position, or position plus orientation). On 100 random tests the "
        "position-only version converged in 100% of cases. The full-pose version converged in "
        "87% when the start was perturbed by 0.3 rad. When the solver tracks a trajectory "
        "(warm start from the previous solution) it converged on 92.1% of points with a "
        "<b>mean error of 0.019 mm (max 0.85 mm)</b>. From random starting points it "
        "converged on 94.7% with a mean error of 0.036 mm."),
      fig("04_jacobian_convergence.png", "DLS convergence from the home pose: the error drops "
          "below 1e-5 in about 10 iterations.", 0.8),
      fig("04_ik_trajectory_tracking.png", "Jacobian IK tracking trajectory 5: recorded joint "
          "angles against solved joint angles. Where the curves split (q2-q4), the solver moved to "
          "another elbow/wrist branch that reaches the same end-effector pose."),
      P("6.3 Singularities", h2),
      P("The manipulability index w = sqrt(det(J J^T)) measures how far a configuration is from a "
        "singularity. It drops to zero in three cases: the wrist singularity (q5 = 0), the elbow "
        "singularity (q3 = 0, arm fully stretched), and the shoulder singularity (wrist centre on "
        "the base axis). Near these, the analytical IK loses a solution branch and the Jacobian "
        "method slows down, which explains most of its convergence failures."),
      fig("04_manipulability.png", "Manipulability along a trajectory. The dips mark the "
          "configurations that come close to a singularity.", 0.85)]

# ---------------- 7 ML ----------------
s += [P("7. Machine-Learning Comparison", h1),
      P("<font face='Courier'>05_ml_models.ipynb</font> tests whether FK can be <i>learned</i> "
        "from data, without knowing the kinematic model. The inputs are sin(q) and cos(q) of the "
        "six joints (12 features); the outputs are x, y, z. The data is split <b>by trajectory</b> "
        "(GroupShuffleSplit, 80/20), so test samples never come from a trajectory seen in "
        "training. A random row split would leak almost identical neighbouring samples into the "
        "test set and give over-optimistic scores. The features are scaled with StandardScaler."),
      table([["Model", "MAE (mm)", "Mean 3D error (mm)", "Max 3D error (mm)", "R2"],
             ["Decision Tree (depth 15)", "97.6", "196.4", "596.2", "0.820"],
             ["Random Forest (100 trees)", "61.0", "122.5", "404.6", "0.931"],
             ["XGBoost (600 trees)", "59.3", "122.4", "581.0", "0.920"],
             ["Deep NN (128-128-64)", "24.0", "48.1", "189.7", "0.988"],
             ["<b>DH FK (analytical)</b>", "<b>0.80</b>", "<b>1.60</b>", "<b>4.38</b>", "<b>0.99999</b>"]],
            [0.32, 0.14, 0.2, 0.2, 0.14], "Results on the held-out test trajectories."),
      fig("05_model_comparison_error.png", "Mean 3D error of each model (lower is better).", 0.8),
      fig("06_ml_vs_dh.png", "The best learned model against the analytical DH model.", 0.8),
      P("The neural network is clearly the best learned model, because FK is a smooth function, "
        "which is what neural networks approximate well. Tree models predict piecewise-constant "
        "values and cannot follow a smooth surface in 12 dimensions. Even so, the network is about "
        "<b>30 times less accurate</b> than the analytical model. The analytical model needs no "
        "training data and also gives the orientation, the Jacobian and the IK. ML only becomes "
        "useful when the kinematic model is unknown or inaccurate (for example to learn the residual "
        "error of a worn or uncalibrated robot)."),
      fig("05_nn_loss.png", "Training and validation loss of the neural network.", 0.7)]

# ---------------- 8 Visualization ----------------
s += [PageBreak(), P("8. Visualization and GUI", h1),
      P("The arm configuration, the end-effector path and the workspace are shown with Matplotlib "
        "in the notebooks and with interactive Plotly 3D in the GUI."),
      fig("03_trajectory.png", "Trajectory 5: measured end-effector path against the "
          "FK prediction, with the arm drawn.", 0.75),
      fig("03_workspace.png", "Workspace from random joint configurations: a thick spherical "
          "shell of about 0.85 m outer radius.", 0.75),
      P("Interactive application", h2),
      P("<font face='Courier'>app.py</font> (Streamlit, run with "
        "<font face='Courier'>streamlit run app.py</font>) gives an interactive version of the whole "
        "project. The sidebar has a slider for each joint, ready-made poses, and a random dataset "
        "pose. It has six tabs:"),
      *bullets(["<b>Forward Kinematics:</b> 3D arm, the T matrix, the frame of every joint, the "
                "Jacobian and a singularity warning.",
                "<b>Inverse Kinematics:</b> enter a target pose, see all analytical solutions or the "
                "Jacobian solution, and send a solution back to the sliders.",
                "<b>ML Prediction:</b> compare the trained models with exact FK for the current pose.",
                "<b>Trajectory Player:</b> animated playback of any trajectory from the dataset.",
                "<b>Workspace:</b> interactive 3D point cloud of the reachable space.",
                "<b>Results:</b> the result tables and saved figures."])]

# ---------------- 9 Evaluation ----------------
s += [P("9. Evaluation, Limitations and Conclusion", h1),
      P("9.1 Verification and error analysis", h2),
      table([["Task", "Method", "Mean error (mm)", "Max error (mm)", "Reference"],
             ["FK", "DH / Algebraic / Geometric", "1.609", "4.870", "Measured EE position"],
             ["IK", "Analytical", "4.5e-13", "3.4e-11", "Measured EE pose"],
             ["IK", "Jacobian DLS (tracking)", "0.019", "0.851", "Measured EE pose"],
             ["FK", "Deep NN (learned)", "48.10", "189.74", "Test trajectories"]],
            [0.09, 0.27, 0.17, 0.17, 0.30], "Predicted against reference values."),
      fig("06_fk_error_analysis.png", "FK error analysis: error per axis, error against reach, "
          "and mean error per trajectory. The error is uniform everywhere in the workspace.", 0.85),
      P("The checks confirm that the implementation is correct:"),
      *bullets(["The three FK methods agree to machine precision.",
                "The FK error against measurements equals the sensor noise level.",
                "The analytical Jacobian matches the numerical Jacobian.",
                "The IK round-trip recovers the original joints in 100% of cases."]),
      P("9.2 Limitations", h2),
      *bullets(["<b>Simulated dataset.</b> The data comes from the nominal DH model plus noise, "
                "so it does not contain real effects such as calibration errors, joint elasticity, "
                "gear backlash or thermal drift. On a real robot the FK error would be larger "
                "(typically a few millimetres). Repeating the evaluation on a recorded dataset is "
                "the most important next step.",
                "<b>Nominal DH parameters.</b> No kinematic calibration was done; real UR robots "
                "ship with per-unit corrections to these parameters.",
                "<b>Kinematics only.</b> Velocities, torques, dynamics and collisions (with the "
                "environment or with the robot itself) are not modelled.",
                "<b>Jacobian IK</b> depends on the initial guess, can converge to a local minimum, "
                "and slows down near singularities.",
                "<b>Analytical IK</b> is specific to the UR geometry and does not transfer to "
                "other robots.",
                "<b>ML models</b> learn only position. Their accuracy is limited by the amount of "
                "training data, and they cannot extrapolate outside the training workspace."]),
      P("9.3 Conclusion", h2),
      P("A complete kinematic analysis of the UR5 6-DOF arm was carried out:"),
      *bullets(["The data was explored and cleaned; an FK-based consistency check caught corrupt "
                "rows that a statistical outlier filter alone would miss.",
                "FK was derived with three independent methods that agree exactly and match the "
                "measurements within sensor noise (1.6 mm).",
                "IK was solved in closed form, giving all eight configurations, and with a "
                "damped-least-squares Jacobian solver at sub-millimetre accuracy.",
                "The analytical model was about 30 times more accurate than the best learned "
                "model, and it also gives orientation, IK and singularity information.",
                "An interactive GUI makes all of these results easy to explore."]),
      P("Analytical kinematics remains the right tool when the robot geometry is known. Data-driven "
        "models are a useful complement for correcting errors the nominal model does not capture.")]

# ---------------- References ----------------
s += [P("References", h1)]
refs = ["Universal Robots, \"DH Parameters for calculations of kinematics and dynamics\", "
        "Universal Robots Support Articles.",
        "K. P. Hawkins, \"Analytic Inverse Kinematics for the Universal Robots UR-5/UR-10 Arms\", "
        "Georgia Institute of Technology, Technical Report, 2013.",
        "M. W. Spong, S. Hutchinson, M. Vidyasagar, <i>Robot Modeling and Control</i>, Wiley, 2006.",
        "J. J. Craig, <i>Introduction to Robotics: Mechanics and Control</i>, 3rd ed., Pearson, 2005.",
        "S. R. Buss, \"Introduction to Inverse Kinematics with Jacobian Transpose, Pseudoinverse "
        "and Damped Least Squares Methods\", University of California San Diego, 2004.",
        "B. Siciliano, L. Sciavicco, L. Villani, G. Oriolo, <i>Robotics: Modelling, Planning and "
        "Control</i>, Springer, 2009."]
s += [P(f"[{i + 1}] {r}", ParagraphStyle("ref", parent=body, leftIndent=18, firstLineIndent=-18))
      for i, r in enumerate(refs)]

# ---------------- Appendix ----------------
s += [Spacer(1, 0.6 * cm), P("Appendix: Source Code Structure", h1),
      table([["File", "Purpose"],
             ["00_dataset_generation.ipynb", "Generates the raw UR5 dataset"],
             ["01_data_exploration.ipynb", "Inspection, statistics, joint distributions, plots"],
             ["02_data_cleaning.ipynb", "Duplicates, missing values, IQR, limits, FK residual check"],
             ["03_forward_kinematics.ipynb", "FK with DH, algebraic and geometric methods"],
             ["04_inverse_kinematics.ipynb", "Analytical IK, Jacobian DLS IK, singularities"],
             ["05_ml_models.ipynb", "DT, RF, XGBoost and neural network learning FK"],
             ["06_evaluation.ipynb", "Final evaluation, limitations, conclusion"],
             ["robot_kinematics.py", "Shared kinematics module (FK, IK, Jacobian)"],
             ["app.py", "Streamlit GUI"],
             ["data/, models/, figures/", "Datasets and results, trained models, saved figures"]],
            [0.38, 0.62]),
      P("Run order: install the packages with <font face='Courier'>pip install -r requirements.txt</font>, "
        "run notebooks 00 to 06 in order, then start the GUI with "
        "<font face='Courier'>streamlit run app.py</font>.")]

doc = SimpleDocTemplate(OUT, pagesize=A4, leftMargin=2.2 * cm, rightMargin=2.2 * cm,
                        topMargin=2.0 * cm, bottomMargin=2.0 * cm,
                        title="Kinematic Analysis of the UR5 6-DOF Robotic Arm",
                        author="Intelligent Autonomous Robotics project")
doc.build(s, onFirstPage=on_page, onLaterPages=on_page)
print("saved", OUT)
