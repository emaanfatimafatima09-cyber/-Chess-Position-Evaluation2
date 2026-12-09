
import streamlit as st
import numpy as np
import joblib
import chess
from pathlib import Path

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Chess Position Evaluation",
    page_icon="♟️",
    layout="wide"
)

# =====================================================
# 2. MODEL CONFIGURATION
# =====================================================



CLASS_NAMES = [
    "Black Winning",
    "Balanced",
    "White Winning"
]

PIECES = "PNBRQKpnbrqk"


from huggingface_hub import hf_hub_download

@st.cache_resource
def load_model():
    model_path = hf_hub_download(
        repo_id="Emanyyyy/chessevaluation2",
        filename="chess_extra_trees_model.joblib",
        repo_type="model"
    )

    return joblib.load(model_path)



# =====================================================
# 3. FEATURE EXTRACTION
# =====================================================

def extract_features(fen):

    try:
        chess.Board(fen)
    except ValueError as error:
        raise ValueError(f"Invalid FEN position: {error}")

    parts = fen.split()
    rows = parts[0].split("/")

    board = []

    for row in rows:
        current_row = []

        for char in row:
            if char.isdigit():
                current_row.extend(["."] * int(char))
            else:
                current_row.append(char)

        board.append(current_row)

    if len(board) != 8 or any(len(row) != 8 for row in board):
        raise ValueError("Invalid FEN board structure.")

    features = []

    # 1. One-hot board encoding: 12 x 64 = 768

    for piece in PIECES:
        for r in range(8):
            for c in range(8):
                features.append(int(board[r][c] == piece))

    # 2. Piece counts

    counts = {
        piece: sum(row.count(piece) for row in board)
        for piece in PIECES
    }

    for piece in PIECES:
        features.append(counts[piece])

    # 3. Material balance

    white_material = (
        counts["P"] + 3 * counts["N"] + 3 * counts["B"]
        + 5 * counts["R"] + 9 * counts["Q"]
    )

    black_material = (
        counts["p"] + 3 * counts["n"] + 3 * counts["b"]
        + 5 * counts["r"] + 9 * counts["q"]
    )

    features.extend([
        white_material,
        black_material,
        white_material - black_material,
        white_material + black_material
    ])

    # 4. Pawn structure

    white_pawns = [
        (r, c) for r in range(8) for c in range(8)
        if board[r][c] == "P"
    ]

    black_pawns = [
        (r, c) for r in range(8) for c in range(8)
        if board[r][c] == "p"
    ]

    white_files = [
        sum(board[r][c] == "P" for r in range(8))
        for c in range(8)
    ]

    black_files = [
        sum(board[r][c] == "p" for r in range(8))
        for c in range(8)
    ]

    features.extend(white_files)
    features.extend(black_files)

    white_doubled = sum(max(0, x - 1) for x in white_files)
    black_doubled = sum(max(0, x - 1) for x in black_files)

    white_isolated = 0
    black_isolated = 0

    for c in range(8):

        if white_files[c] > 0:
            left = white_files[c - 1] if c > 0 else 0
            right = white_files[c + 1] if c < 7 else 0

            if left == 0 and right == 0:
                white_isolated += white_files[c]

        if black_files[c] > 0:
            left = black_files[c - 1] if c > 0 else 0
            right = black_files[c + 1] if c < 7 else 0

            if left == 0 and right == 0:
                black_isolated += black_files[c]

    white_passed = 0
    black_passed = 0

    for r, c in white_pawns:

        enemy_ahead = any(
            br < r and abs(bc - c) <= 1
            for br, bc in black_pawns
        )

        if not enemy_ahead:
            white_passed += 1

    for r, c in black_pawns:

        enemy_ahead = any(
            wr > r and abs(wc - c) <= 1
            for wr, wc in white_pawns
        )

        if not enemy_ahead:
            black_passed += 1

    features.extend([
        white_doubled,
        black_doubled,
        white_isolated,
        black_isolated,
        white_passed,
        black_passed
    ])

    # 5. King positions

    white_king = None
    black_king = None

    for r in range(8):
        for c in range(8):

            if board[r][c] == "K":
                white_king = (r, c)

            elif board[r][c] == "k":
                black_king = (r, c)

    for king in [white_king, black_king]:

        if king is None:
            features.extend([-1, -1])

        else:
            features.extend([king[0], king[1]])

    # 6. King pawn protection

    white_shield = 0
    black_shield = 0

    if white_king:

        r, c = white_king

        for rr in [r - 1, r - 2]:
            for cc in [c - 1, c, c + 1]:

                if 0 <= rr < 8 and 0 <= cc < 8:
                    white_shield += int(board[rr][cc] == "P")

    if black_king:

        r, c = black_king

        for rr in [r + 1, r + 2]:
            for cc in [c - 1, c, c + 1]:

                if 0 <= rr < 8 and 0 <= cc < 8:
                    black_shield += int(board[rr][cc] == "p")

    features.extend([white_shield, black_shield])

    # 7. Center occupancy

    white_center = 0
    black_center = 0

    for r in [2, 3, 4, 5]:
        for c in [2, 3, 4, 5]:

            if board[r][c] in "PNBRQK":
                white_center += 1

            elif board[r][c] in "pnbrqk":
                black_center += 1

    features.extend([
        white_center,
        black_center,
        white_center - black_center
    ])

    # 8. Rooks on open and semi-open files

    white_open_rooks = 0
    black_open_rooks = 0

    for r in range(8):
        for c in range(8):

            if board[r][c] == "R":

                if white_files[c] == 0 and black_files[c] == 0:
                    white_open_rooks += 1

                elif white_files[c] == 0:
                    white_open_rooks += 0.5

            elif board[r][c] == "r":

                if white_files[c] == 0 and black_files[c] == 0:
                    black_open_rooks += 1

                elif black_files[c] == 0:
                    black_open_rooks += 0.5

    features.extend([
        white_open_rooks,
        black_open_rooks
    ])

    # 9. Bishop pair

    features.extend([
        int(counts["B"] >= 2),
        int(counts["b"] >= 2)
    ])

    # 10. Side to move

    features.append(
        1 if len(parts) > 1 and parts[1] == "w" else -1
    )

    # 11. Castling rights

    castling = parts[2] if len(parts) > 2 else "-"

    features.extend([
        int("K" in castling),
        int("Q" in castling),
        int("k" in castling),
        int("q" in castling)
    ])

    # 12. En-passant file

    ep = parts[3] if len(parts) > 3 else "-"
    ep_file = "abcdefgh".find(ep[0]) if ep != "-" else -1

    features.extend([
        int(ep_file == c) for c in range(8)
    ])

    # 13. Move counters

    halfmove = int(parts[4]) if len(parts) > 4 else 0
    fullmove = int(parts[5]) if len(parts) > 5 else 1

    features.extend([
        min(halfmove, 100),
        min(fullmove, 200)
    ])

    return np.array(features, dtype=np.float32)


# =====================================================
# 4. PREDICTION FUNCTION
# =====================================================

def predict_position(fen):

    model = load_model()

    features = extract_features(fen)

    expected_features = getattr(model, "n_features_in_", None)

    if expected_features is not None:
        if len(features) != expected_features:
            raise ValueError(
                f"Feature mismatch! Model expects "
                f"{expected_features}, but extractor produced "
                f"{len(features)}."
            )

    if len(features) != 834:
        raise ValueError(
            f"Expected 834 features, got {len(features)}."
        )

    input_data = features.reshape(1, -1)

    prediction = model.predict(input_data)[0]

    if prediction not in [0, 1, 2]:
        raise ValueError(
            f"Unexpected model class: {prediction}"
        )

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]

    return prediction, probabilities, model


# =====================================================
# 5. CSS STYLING
# =====================================================


# =====================================================
# 5. CSS STYLING
# =====================================================

st.markdown("""

<style>

/* MAIN DASHBOARD - WHITE BACKGROUND */
.stApp {
    background: #FFFFFF !important;
    color: #000000 !important;
}

/* MAIN AREA TEXT - BLACK */
[data-testid="stMain"],
[data-testid="stMain"] p,
[data-testid="stMain"] span,
[data-testid="stMain"] label,
[data-testid="stMain"] li {
    color: #000000;
}

/* SIDEBAR - DARK GREEN */
[data-testid="stSidebar"] {
    background: #193D32 !important;
}

[data-testid="stSidebar"] * {
    color: #F3F0E6;
}

/* MAIN TITLE */
.main-title {
    color: #102820 !important;
    font-size: 34px;
    font-weight: 800;
}

.subtitle {
    color: #555555 !important;
    font-size: 14px;
}

/* SECTION CARDS */
.section-card {
    background: #F7F7F2;
    color: #000000;
    padding: 22px;
    border-radius: 15px;
    border: 1px solid #DDDDDD;
    margin-bottom: 15px;
}

/* METRIC CARDS */
.metric-card {
    background: #F7F7F2;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #DDDDDD;
    text-align: center;
}

.metric-title {
    color: #444444 !important;
    font-size: 13px;
}

.metric-value {
    color: #102820 !important;
    font-size: 23px;
    font-weight: bold;
}

/* TEXT AREA */
.stTextArea textarea {
    background: #FFFFFF !important;
    color: #000000 !important;
    border: 2px solid #C6A76B !important;
    border-radius: 10px !important;
}

/* BUTTONS */
.stButton button {
    background: #C6A76B;
    color: #102820 !important;
    border-radius: 9px;
    border: none;
    font-weight: bold;
    width: 100%;
    min-height: 42px;
}

.stButton button:hover {
    background: #E0C58F;
    color: #102820 !important;
}

/* HEADINGS */
h1, h2, h3, h4 {
    color: #102820 !important;
}

/* TOP HEADER */
header[data-testid="stHeader"],
[data-testid="stToolbar"] {
    background-color: #FFFFFF !important;
}

/* INFO AND SUCCESS BOXES */
[data-testid="stAlert"],
[data-testid="stAlert"] > div {
    background-color: #F7F7F2 !important;
    border: 1px solid #DDDDDD !important;
    border-radius: 10px !important;
}

/* ALERT TEXT */
[data-testid="stAlert"] p,
[data-testid="stAlert"] span {
    color: #000000 !important;
}

/* ALERT ICON */
[data-testid="stAlert"] svg {
    color: #C6A76B !important;
}

/* SIDEBAR MODEL STATUS */
[data-testid="stSidebar"] [data-testid="stAlert"] {
    background-color: #193D32 !important;
    color: #F3F0E6 !important;
}

/* SPACE BETWEEN CARDS AND INFO BOX */
[data-testid="stMain"] [data-testid="stAlert"] {
    margin-top: 18px !important;
}

</style>

""", unsafe_allow_html=True)





# =====================================================
# 6. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown("# ♟ CHESS AI")
    st.caption("INTELLIGENT CHESS ANALYSIS")
    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Position Analysis",
            "Model Information",
            "About Project"
        ]
    )

    st.divider()
    st.markdown("### MODEL STATUS")

   
    try:
        load_model()
        st.success("Hugging Face Model Connected")
    except Exception as error:
        st.warning("Model Connection Failed")


    st.caption("ExtraTrees Classifier")
    st.caption("834 Input Features")
    st.caption("3 Prediction Classes")


# =====================================================
# 7. HEADER
# =====================================================

st.markdown(
    '<div class="main-title">♟ Chess Position Evaluation</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'AI-Powered Chess Position Analysis and Prediction'
    '</div>',
    unsafe_allow_html=True
)

st.divider()


# =====================================================
# 8. DASHBOARD PAGE
# =====================================================

if page == "Dashboard":

    col1, col2 = st.columns([1.1, 1])

    with col1:

        st.image(
            "https://images.unsplash.com/photo-1586165368502-1bad197a6461",
            use_container_width=True
        )

    with col2:

        st.markdown("### Welcome to Chess AI")

        st.write(
            "Analyze chess positions using a trained "
            "ExtraTrees Machine Learning Classifier."
        )

        st.markdown("""
        <div class="section-card">
            <h3>♟ AI Prediction System</h3>
            <p>♟ Black Winning</p>
            <p>♟ Balanced Position</p>
            <p>♟ White Winning</p>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("### Project Overview")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">ML Algorithm</div>
            <div class="metric-value">ExtraTrees</div>
        </div>
        """, unsafe_allow_html=True)

    with c2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Input Features</div>
            <div class="metric-value">834</div>
        </div>
        """, unsafe_allow_html=True)

    with c3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-title">Prediction Classes</div>
            <div class="metric-value">3</div>
        </div>
        """, unsafe_allow_html=True)

    st.info(
        "Open Position Analysis to play chess and evaluate "
        "the current board using the trained model."
    )


# =====================================================
# 9. POSITION ANALYSIS PAGE
# =====================================================

elif page == "Position Analysis":

    st.markdown("### ♜ Interactive Chess Position Analysis")

    PIECE_SYMBOLS = {
        "P": "♙", "N": "♘", "B": "♗",
        "R": "♖", "Q": "♕", "K": "♔",
        "p": "♟", "n": "♞", "b": "♝",
        "r": "♜", "q": "♛", "k": "♚"
    }

    if "game_board" not in st.session_state:
        st.session_state.game_board = chess.Board()

    if "selected_square" not in st.session_state:
        st.session_state.selected_square = None

    board = st.session_state.game_board
    selected = st.session_state.selected_square

    turn_name = "White" if board.turn == chess.WHITE else "Black"

    st.info(f"{turn_name} to move")

    if board.is_check():
        st.warning(f"{turn_name} is in check.")

    if board.is_game_over():
        outcome = board.outcome()
        termination = (
            outcome.termination.name.replace("_", " ").title()
            if outcome else "Game Over"
        )
        st.success(f"Game over: {board.result()} — {termination}")

    # CHESSBOARD

    st.subheader("Two-Player Chess")

    for rank in range(7, -1, -1):

        cols = st.columns(8, gap="small")

        for file_index in range(8):

            square = chess.square(file_index, rank)
            piece = board.piece_at(square)

            symbol = (
                PIECE_SYMBOLS.get(piece.symbol(), " ")
                if piece else " "
            )

            square_name = chess.square_name(square)
            is_selected = selected == square

            legal_targets = []

            if selected is not None:
                legal_targets = [
                    move.to_square
                    for move in board.legal_moves
                    if move.from_square == selected
                ]

            if is_selected:
                label = "▶ " + symbol
            elif square in legal_targets:
                label = "• " + symbol
            else:
                label = symbol

            with cols[file_index]:

                if st.button(
                    label,
                    key=f"square_{square_name}",
                    use_container_width=True,
                    help=square_name
                ):

                    if selected is None:

                        if piece and piece.color == board.turn:
                            st.session_state.selected_square = square

                    else:

                        move = chess.Move(selected, square)

                        moving_piece = board.piece_at(selected)

                        # Automatic queen promotion

                        if (
                            moving_piece
                            and moving_piece.piece_type == chess.PAWN
                            and chess.square_rank(square) in (0, 7)
                        ):
                            move = chess.Move(
                                selected,
                                square,
                                promotion=chess.QUEEN
                            )

                        if move in board.legal_moves:

                            board.push(move)
                            st.session_state.selected_square = None

                        elif piece and piece.color == board.turn:

                            st.session_state.selected_square = square

                        else:

                            st.session_state.selected_square = None

                    st.rerun()

    # UNDO AND RESET

    left, right = st.columns(2)

    with left:

        if st.button(
            "↶ Undo Last Move",
            use_container_width=True,
            disabled=(len(board.move_stack) == 0)
        ):

            board.pop()
            st.session_state.selected_square = None
            st.rerun()

    with right:

        if st.button(
            "⟳ Reset Game",
            use_container_width=True
        ):

            st.session_state.game_board = chess.Board()
            st.session_state.selected_square = None
            st.rerun()

    st.caption(
        "Select a piece, then select its destination square. "
        "Only legal moves are allowed. Pawn promotion is automatic to queen."
    )

    # MOVE HISTORY AND FEN

    with st.expander("Move History and FEN"):

        if board.move_stack:

            replay = chess.Board()
            history = []

            for move in board.move_stack:

                san = replay.san(move)
                history.append(san)
                replay.push(move)

            st.write(
                "  ".join(
                    f"{i + 1}. {move}"
                    for i, move in enumerate(history)
                )
            )

        else:

            st.write("No moves played yet.")

        current_fen = board.fen()
        st.code(current_fen, language="text")

    st.divider()

    # MACHINE LEARNING EVALUATION

    st.subheader("Machine Learning Position Evaluation")

    st.write(
        "Evaluate the current chessboard position using "
        "the trained ExtraTrees classification model."
    )

    if st.button(
        "♟ Evaluate Current Position",
        type="primary",
        use_container_width=True
    ):

        try:

            prediction, probabilities, model = predict_position(
                board.fen()
            )

            st.divider()
            st.markdown("### Prediction Result")

            st.success(CLASS_NAMES[int(prediction)])

            if probabilities is not None:

                st.markdown("### Class Probability Analysis")

                for class_index, probability in zip(
                    model.classes_,
                    probabilities
                ):

                    class_index = int(class_index)

                    if 0 <= class_index < len(CLASS_NAMES):

                        label = CLASS_NAMES[class_index]

                        st.write(
                            f"**{label}: {probability * 100:.2f}%**"
                        )

                        st.progress(float(probability))

        except ValueError as error:

            st.error(str(error))

        except FileNotFoundError as error:

            st.error(str(error))

        except Exception as error:

            st.error(f"Prediction failed: {error}")


# =====================================================
# 10. MODEL INFORMATION PAGE
# =====================================================

elif page == "Model Information":

    st.markdown("### Model Details")

    st.markdown("""
    <div class="section-card">
        <h3>ExtraTrees Classifier</h3>
        <p>Model Type: Supervised Machine Learning</p>
        <p>Algorithm: Tuned ExtraTrees Classifier</p>
        <p>Input Features: 834</p>
        <p>Output Classes: 3</p>
        <p>Prediction Method: Classification</p>
    </div>
    """, unsafe_allow_html=True)

    st.info(
        "The model predicts chess position categories "
        "using features extracted from FEN notation."
    )

   
    try:
        model = load_model()

        st.success("Model loaded successfully.")

        if hasattr(model, "n_features_in_"):
            st.write(
                f"Model Expected Features: {model.n_features_in_}"
            )

        if hasattr(model, "classes_"):
            st.write(
                f"Model Classes: {list(model.classes_)}"
            )

    except Exception as error:
        st.error(f"Model loading failed: {error}")


# =====================================================
# 11. ABOUT PROJECT PAGE
# =====================================================

elif page == "About Project":

    st.markdown("### About This Project")

    st.markdown("""
    <div class="section-card">

        <h3>Chess Position Evaluation Using Machine Learning</h3>

        <p>
        This project uses a trained ExtraTrees Classifier
        to evaluate chess positions.
        </p>

        <p>
        Developed using Python, Streamlit, NumPy,
        Joblib, Python-Chess and Scikit-learn.
        </p>

        <p>Three Prediction Categories:</p>

        <p>♟ Black Winning</p>
        <p>♟ Balanced</p>
        <p>♟ White Winning</p>

    </div>
    """, unsafe_allow_html=True)


# =====================================================
# 12. FOOTER
# =====================================================

st.divider()

st.caption(
    "Chess AI | Tuned ExtraTrees Classifier | "
    "834 Input Features"
)
