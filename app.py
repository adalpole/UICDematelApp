import streamlit as st
import streamlit_authenticator as stauth
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yaml
import base64
import networkx as nx
from io import BytesIO

from yaml.loader import SafeLoader

### Load / write needed files

# Authentication system
# Configuration file based on yaml
with open("config.yaml") as file:
    config = yaml.load(file, Loader=SafeLoader)

authenticator = stauth.Authenticate(
    credentials=config["credentials"],
    cookie_name=config["cookie"]["name"],
    key=config["cookie"]["key"],
    cookie_expiry_days=config["cookie"]["expiry_days"]
)

# Compute DEMATEL total influence matrix
def compute_dematel(matrix):
    matrix = np.array(matrix)
    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)
    s = max(row_sums.max(), col_sums.max())
    norm_matrix = matrix/s
    identity = np.eye(len(norm_matrix))
    I_X = identity - norm_matrix
    I_X_inv = np.linalg.inv(I_X)
    total_influence = I_X_inv@norm_matrix
    return total_influence

#Computer R, C, Prominence and Relation for IML
def compute_rc(total_matrix):
    R = np.sum(total_matrix, axis=1)  # Row sum (received influence)
    C = np.sum(total_matrix, axis=0)  # Column sum (given influence)
    Prominence = R + C
    Relation = R - C
    return R, C, Prominence, Relation

# Function to validate the matrix
def validate_matrix(matrix, row_headers, col_headers):
    errors = []

    # Check if headers match and are in the same order
    if row_headers != col_headers:
        errors.append("Row and column headers do not match or are not in the same order.")

    # Check values in the matrix
    for i, row in enumerate(matrix):
        for j, val in enumerate(row):
            if not isinstance(val, (int, float)):
                errors.append(f"Invalid type at position ({i+1},{j+1}): {val} (must be a number)")
            elif val < 0 or val > 4:
                errors.append(f"Value out of range at position ({i+1},{j+1}): {val} (must be between 0 and 4)")
            if i == j and val != 0:
                errors.append(f"Main diagonal element at ({i+1},{j+1}) is {val} (must be 0)")

    return errors if errors else "Matrix is valid."

# Get the weighted directed graph for plotting
def get_weighted_graph(data):
    G = nx.DiGraph()
    G.add_nodes_from(data.columns)
    for i, src in enumerate(data.columns):
        for j, dst in enumerate(data.columns):
            weight = data.iloc[i, j]
            if weight != 0:
                G.add_edge(src, dst, weight=weight)
    return G

def weightPR(data):
    G = nx.DiGraph()
    G.add_nodes_from(data.columns)
    for i, src in enumerate(data.columns):
        for j, dst in enumerate(data.columns):
            weight = data.iloc[i, j]
            if weight != 0:
                G.add_edge(src, dst, weight=weight)
    
    # Compute weighted centralities
    pagerank_centrality = nx.pagerank(G, alpha=0.85, weight='weight')

    centrality_df = pd.DataFrame({
        'Weighted PageRank Centrality': pd.Series(pagerank_centrality)
    })

    return centrality_df

# Function to create a download link for a DataFrame
def get_table_download_link(df):
    """
    Generates a link allowing the data in a given panda dataframe to be downloaded
    in:  dataframe
    out: href string
    """
    csv = df.to_csv(index=False)
    b64 = base64.b64encode(csv.encode()).decode()  # some strings <-> bytes conversions necessary here
    href = f'<a href="data:file/csv;base64,{b64}" download="matrix.csv">Download csv file</a>'
    return href

st.sidebar.image("DEMATELappLogo.jpg", use_container_width=True)

# Login page (on sidebar)
try:
    authenticator.login(location='sidebar')
    
except Exception as e:
    st.error(e)

if st.session_state.get('authentication_status'):
    authenticator.logout(location='sidebar')
    st.sidebar.write(f'Welcome *{st.session_state.get("name")}*')
    st.sidebar.info("❓ Need help? Contact support: **adalberto.polenghi@polimi.it**")
    st.sidebar.info("👮🏼 No data or information will be stored. Everything will be processed, returned and permanentaly cancelled upon your log out.")
    st.sidebar.info(" Current version: 📟 v1.2 - 2025-07-03")

    st.sidebar.markdown("---")  # Add a horizontal line for separation
    st.sidebar.info("👨‍💻 Developed by Politecnico di Milano - Department of Management, Economics and Industrial Engineering - Manufacturing Group")
    st.sidebar.info("🌐 Website: [polimi.it](https://www.polimi.it)")
    st.sidebar.info("✌ Follow the Manufacturing Group on linkedin! [MFG on Linkedin](https://it.linkedin.com/company/polimi-school-of-management-manufacturing-group)")


    

    # App title
    st.title("🔍 DEMATEL App")

    # Step 1: **Select and add value components as factors to DEMATEL matrix**
    st.header(" 1️⃣ Step 1: Add value components as factors to DEMATEL matrix")
    st.write("In this step, you should add useful value components for your use case. Please insert one value compinent at a time by writing it in the blank cell and then pressing Add value component button.")

    if "factors" not in st.session_state:
        st.session_state.factors = []

    if "matrix" not in st.session_state:
        num_factors = len(st.session_state.factors)
        st.session_state.matrix = np.zeros((num_factors, num_factors))

    new_factor = st.text_input("Insert a new value component:")
    if st.button("Add value component"):
        if new_factor and new_factor not in st.session_state.factors:
            st.session_state.factors.append(new_factor)

            num_factors = len(st.session_state.factors)
            old_matrix = np.array(st.session_state.matrix)
            new_matrix = np.zeros((num_factors, num_factors))

            min_size = min(len(old_matrix), num_factors)
            new_matrix[:min_size, :min_size] = old_matrix[:min_size, :min_size]
        
            st.session_state.matrix = new_matrix
    
    st.info("ℹ️ By clicking on Add value component, you will update the list of component and the matrix accordingly.")
    st.write("❗️ If you want to remove a value component, please deselect it from the list below (that will appear as soon as one value component will be inputted). If you want instead to remove all value components, please press the button Reset button below the chcecklist.")

    # Display the list of factors with checkboxes
    factors_copy = st.session_state.factors.copy()  # Create a copy of the factors list
    for i, factor in enumerate(st.session_state.factors):
        checkbox = st.checkbox(factor, value=True, key=f"factor_{i}")
        if not checkbox:
            # If the checkbox is unchecked, remove the factor from the list
            index = st.session_state.factors.index(factor)  # Get the index of the factor in the original list
            st.session_state.factors.pop(index)
            st.session_state.matrix = np.delete(st.session_state.matrix, index, axis=0)
            st.session_state.matrix = np.delete(st.session_state.matrix, index, axis=1)
            #st.session_state.matrix = np.array(st.session_state.matrix)
 
    # Reset button to clear all factors and matrix
    st.write("❗️ If you want to remove all value components, please press the button Reset.")

    if st.button("Reset"):
        st.session_state.factors = []
        num_factors = len(st.session_state.factors)
        st.session_state.matrix = np.zeros((num_factors, num_factors))

    # Display the matrix with empty cells and interesting value components on rows and columns
    if st.session_state.factors:
        num_factors = len(st.session_state.factors)
        if "matrix" not in st.session_state or st.session_state.matrix.shape != (num_factors, num_factors):
            new_matrix = np.zeros((num_factors, num_factors))

            if "matrix" in st.session_state:  # Se esiste già una matrice, copia i dati esistenti
                min_size = min(st.session_state.matrix.shape[0], num_factors)
                new_matrix[:min_size, :min_size] = st.session_state.matrix[:min_size, :min_size]
        
            st.session_state.matrix = new_matrix  # Aggiorna la matrice

        matrix_df = pd.DataFrame(st.session_state.matrix, index=st.session_state.factors, columns=st.session_state.factors)

        st.session_state.matrix = np.array(matrix_df)
        st.write(" ❗️ The following table is not editable, it is useful to check correcteness of inputs as these will be used in later steps of DEMATEL.")
        st.write(matrix_df)

    # Step 2: **Fill the DEMATEL matrix**
    st.header(" 2️⃣ Step 2: Fill the DEMATEL matrix")
    st.write("In this step, you will fill the DEMATEL matrix by assigning the influence between the value components."
    "You can do this in two ways: by entering the values manually via Web interface or by uploading a CSV file.")

    st.info("ℹ️ Choose the most convenient way for you to fill the DEMATEL matrix. If you will go for the Web version, remind to download the matrix for your own records. "
    "If you already have a compliant DEMATEL matrix, you can upload it and skip the web-based manual input.")
    st.info(" 🦾 If you like to use a free-rider mode, you can also upload the matrix by filling in the value components and influence value on your own and directly in a spreadsheet; the DEMATEL APP will just work as computational tool; however, you need to take care of the input.")


    col1, col2 = st.columns(2)

    with col1:
        if st.button("Manual input via Web interface"):
            st.session_state['mode'] = "online"

    with col2:
        if st.button("Do it by uploading a CSV file"):
            st.session_state['mode'] = "offline"

    if st.session_state.get('mode') == "online":
        st.subheader("Step 2.1 Manual input via Web interface")
        st.write("Fill the DEMATEL matrix by assigning the influence between the value components."
        "The influence should be in the range 0 - 4, where 0 means no influence and 4 means very high influence.")

        if "matrix_def" not in st.session_state:
            num_factors = len(st.session_state.factors)
            st.session_state.matrix_def = np.zeros((num_factors, num_factors))

        matrix_new = st.data_editor(matrix_df, key="matrix_editor", use_container_width=True)
        st.session_state.matrix_def = matrix_new.values

        invalid_values = (st.session_state.matrix_def < 0) | (st.session_state.matrix_def > 4)

        if invalid_values.any().any():
            st.error("❌ Error: Only values in range 0 - 4!")
        
        st.write("If you would like to download your matrix, please click the button below.")
        if st.button("Download filled in matrix"):
            st.write(matrix_new)
            # Include the factors as both row and column headers
            matrix_template = pd.DataFrame(matrix_new, index=st.session_state.factors, columns=st.session_state.factors)
            csv = matrix_template.to_csv(index=True)  # Include row headers (factors)
            b64 = base64.b64encode(csv.encode()).decode()  # Encode to base64 for download
            href = f'<a href="data:file/csv;base64,{b64}" download="filled_matrix.csv">Download filled matrix</a>'
            st.markdown(href, unsafe_allow_html=True)

    if st.session_state.get('mode') == "offline":
        st.subheader("Step 2.1 Do it by uploading a CSV file")

        st.write("Download a CSV file containing your DEMATEL matrix based on selected value components (choices above).")
        if st.button("Download matrix template"):
            # Include the factors as both row and column headers
            matrix_template = pd.DataFrame(st.session_state.matrix, index=st.session_state.factors, columns=st.session_state.factors)
            csv = matrix_template.to_csv(index=True)  # Include row headers (factors)
            b64 = base64.b64encode(csv.encode()).decode()  # Encode to base64 for download
            href = f'<a href="data:file/csv;base64,{b64}" download="matrix_template.csv">Download matrix template</a>'
            st.markdown(href, unsafe_allow_html=True) 

        st.write("Upload a CSV file containing the DEMATEL matrix. If you already have a matrix, please check compliance with what inserted above.")

        uploaded_file = st.file_uploader("Choose a file for DEMATEL matrix")
        if uploaded_file is not None:
            try:
                # Read the CSV file with headers for rows and columns
                matrix = pd.read_csv(uploaded_file, index_col=0, header=0)  # Adjust delimiter if necessary
                st.session_state.matrix_def = matrix.values
                # Check if the matrix is square
                if matrix.shape[0] != matrix.shape[1]:
                    st.error("❌ Error: The uploaded matrix must be square (same number of rows and columns).")
                else:
                    st.write("✅ Matrix uploaded successfully:")
                    st.write(matrix)
                    st.session_state.factors = matrix.columns.tolist()
            except Exception as e:
                st.error(f"Error reading the file: {e}")
        st.info("A preview of the table is shown here for you final check before running the computation. You can always upload a new matrix if you find errors.")

    st.write("❗️ If you want, you can validate the matrix before launching, or getting help if the computation does not work out for numerical reasons related to inpout matrix")

    if st.button("Validate matrix for DEMATEL"):
        # Validate the matrix
        validation_result = validate_matrix(st.session_state.matrix_def, st.session_state.factors, st.session_state.factors)
        if validation_result == "Matrix is valid.":
            st.success("✅ Matrix is valid.")
        else:
            st.error(f"❌ Error: {validation_result}")
    st.info("It is not mandatory to validate the matrix, but it is highly recommended to do so. If you are sure of your inputs, you can skip this step and go directly to the computation of the DEMATEL total influence matrix.")
    

    # Step 3: **Compute DEMATEL total influence matrix**
    st.header(" 3️⃣ Step 3: Compute DEMATEL total influence matrix")
    st.write("In this step, you will compute the DEMATEL total influence matrix based on the filled DEMATEL matrix."
    "Also, you will compute the R, C, Prominence and Relation for each value component that will allow further reflection on the generated value network.")

 
    if st.button("📊 Go DEMATEL, go!"):
            try:
                matrix_values = st.session_state.matrix_def.tolist()
                total_matrix = compute_dematel(matrix_values)
                # Display Total Influence Matrix
                st.header(" 📈 Total Influence Matrix")
                total_df = pd.DataFrame(total_matrix, index=st.session_state.factors, columns=st.session_state.factors)
                st.dataframe(total_df)

                # **Step 4: Compute R, C, Prominence & Relation**
                st.header("📊 Prominence & Relation Analysis")
                R, C, Prominence, Relation = compute_rc(total_matrix)

                # Create DataFrame with results
                rc_df = pd.DataFrame({
                    "Factor": st.session_state.factors,
                    "R (Received Influence)": R,
                    "C (Given Influence)": C,
                    "R + C (Prominence)": Prominence,
                    "R - C (Relation)": Relation
                }).set_index("Factor")

                # Display results table
                st.dataframe(rc_df)

                # **Step 5: Plot Prominence vs. Relation**
                st.header("📊 Prominence vs. Relation Graph")

                st.markdown("""
                **What does each quadrant mean?**  
                - Top-right quadrant: essential factors, which are characterized by strong relationships and greater prominence
                - Top-left quadrant: determinant factors, which have strong relationships but less prominence
                - Bottom-left quadrant: independent factors, which have weak relationships and less prominence
                - Bottom-right quadrant: impact factors, hence factors with weak relationships but greater prominence 
                
                """)
                fig, ax = plt.subplots()

                # define minima and maxima
                x_min = 0
                x_max = np.max(R+C)
                x_mid = (x_max-x_min)/2
                y_min = -np.max(np.abs(R-C))
                y_max = np.max(np.abs(R-C))
                y_mid = 0

                plt.xlim(0,x_max)
                ax.scatter(Prominence, Relation, color="blue")

                # Colour the four areas (cfr. Cordeiro et al. 2024, journal: Cities)
                ax.fill_between([x_min, x_mid], y_min, y_mid, color="yellow", alpha=0.3)
                ax.fill_between([x_mid, x_max], y_min, y_mid, color="blue", alpha=0.3)
                ax.fill_between([x_min, x_mid], y_mid, y_max, color="red", alpha=0.3)
                ax.fill_between([x_mid, x_max], y_mid, y_max, color="green", alpha=0.3)

                # A significant name for each quadrant
                ax.text(x_mid/2, y_max/2, "Determinant", fontsize=7, ha='center')
                ax.text(x_mid/2, -y_max/2, "Independent", fontsize=7, ha='center')
                ax.text(x_mid+x_mid/2, y_max/2, "Essential", fontsize=7, ha='center')
                ax.text(x_mid+x_mid/2, -y_max/2, "Impact", fontsize=7, ha='center')

                # Assign a color to each factor based on its quadrant
                factor_colors = []
                for i, factor in enumerate(st.session_state.factors):
                    x = Prominence[i]
                    y = Relation[i]
                    if x >= x_mid and y >= 0:
                        color = "#90ee90"   # Light green for Essential
                    elif x < x_mid and y >= 0:
                        color = "#ff6666"   # Light red for Determinant
                    elif x < x_mid and y < 0:
                        color = "#ffff99"   # Light yellow for Independent
                    else:
                        color = "#87cefa"   # Light blue for Impact
                    factor_colors.append(color)
                    ax.text(x, y, factor, fontsize=10, ha='right', color="black")
                # Store the colors in session state for later use
                st.session_state.factor_colors = dict(zip(st.session_state.factors, factor_colors))

                # Add axis labels and grid
                ax.axhline(0, color='black', linestyle='--', linewidth=2)
                ax.axvline(x_mid, color='black', linestyle='--', linewidth=2)
                ax.set_xlabel("Prominence (R + C)")
                ax.set_ylabel("Relation (R - C)")
                ax.set_title("Influential Relation Map")
                st.pyplot(fig)

                # Save the figure as a .jpg file in memory
                buffer = BytesIO()
                fig.savefig(buffer, format="jpg")
                buffer.seek(0)

                # Provide a download button for the figure
                st.download_button(
                    label="Download Figure as JPG",
                    data=buffer,
                    file_name="Influential Relation Map.jpg",
                    mime="image/jpeg"
                )
            except Exception as e:
                st.error(f"Error in computation: {e}")

    # Step 4: **Plot the weighted directed graph**
    st.header(" 4️⃣ Step 4: Calculate the weights of the value components and plot the graph")
    st.write("In this step, you will calculate the weights of the value components based on the DEMATEL total influence matrix and plot the weighted directed graph.")
    st.info("‼ The plot of the graph will show complete results only if the previous steps have been completed successfully. If not, there will be no association with IRM results, but still the graph with VC relationshiops will be shown.")

    if st.button("Calculate weights and plot graph"):
        try:
            # Convert matrix_def to DataFrame with factor labels
            graphData = pd.DataFrame(
                st.session_state.matrix_def,
                index=st.session_state.factors,
                columns=st.session_state.factors
            ).T

            if not all(graphData.columns == graphData.index):
                # Reorder columns to match index, and select only those present in both
                common_labels = [label for label in graphData.index if label in graphData.columns]
                graphData = graphData.loc[common_labels, common_labels]

            # Compute weighted PageRank centrality
            centrality_df = weightPR(graphData)
            st.session_state.centrality_df = centrality_df  # Store in session state

            # Display the centrality results
            st.header("📊 Weighted PageRank Centrality")
            st.dataframe(centrality_df.sort_values(by='Weighted PageRank Centrality', ascending=False))

            # Plot the graph with legend
            st.header("📈 Value components graph")
            weighted_graph = get_weighted_graph(graphData)
            pos = nx.spring_layout(weighted_graph)
            plt.figure(figsize=(10, 8))
            # Get node colors from factor_colors if available, else default to 'lightblue'
            factor_colors = st.session_state.get("factor_colors", {})
            node_colors = [factor_colors.get(node, "lightblue") for node in weighted_graph.nodes()]
            nx.draw(
                weighted_graph,
                pos,
                with_labels=True,
                node_size=2000,
                node_color=node_colors,
                font_size=10,
                font_color='black',
                arrows=True
            )
            edge_labels = nx.get_edge_attributes(weighted_graph, 'weight')
            nx.draw_networkx_edge_labels(weighted_graph, pos, edge_labels=edge_labels)

            # Create legend for node colors
            import matplotlib.patches as mpatches
            legend_labels = {
                "#90ee90": "Essential",
                "#ff6666": "Determinant",
                "#ffff99": "Independent",
                "#87cefa": "Impact"
            }
            handles = []
            for color, label in legend_labels.items():
                handles.append(mpatches.Patch(color=color, label=label))
            plt.legend(handles=handles, title="From IRM", loc="best")

            st.pyplot(plt.gcf())

            # Save the graph figure as a .jpg file in memory
            buffer = BytesIO()
            plt.savefig(buffer, format="jpg")
            buffer.seek(0)

            # Provide a download button for the figure
            st.download_button(
            label="Download Figure as JPG",
            data=buffer,
            file_name="Value Components Graph.jpg",
            mime="image/jpeg"
            )
        except Exception as e:
            st.error(f"Error in computation: {e}")
    
    # Step 5: **Options value evaluation**
    st.header(" 5️⃣ Step 5: Options' strategic index evaluation")
    st.write("In this step, you can evaluate the value of different options based on the DEMATEL total influence matrix and the weighted directed graph.")

    # Step 5.1: Input option names
    st.subheader("Step 5.1: Input Option Names")
    st.write("Enter the names of the options you want to evaluate (e.g., 'preventive maintenance', 'corrective maintenance'). Each option will be a row in the evaluation table.")

    if "options" not in st.session_state:
        st.session_state.options = []

    new_option = st.text_input("Insert a new option name:")
    if st.button("Add option"):
        if new_option and new_option not in st.session_state.options:
            st.session_state.options.append(new_option)

    st.info("Here is the list of options you have added so far:")
    if not st.session_state.options:
        st.write("No options added yet. Please add options to evaluate.")
    else:
        for i, option in enumerate(st.session_state.options):
            st.write(f"{i+1}. {option}")

    # Option to reset all options
    if st.button("Reset options"):
        st.session_state.options = []

    # Step 5.2: Build evaluation table
    st.subheader("Step 5.2: Evaluate Options")

    st.write("Fill in the evaluation table below. Rows are your options, columns are the value components (from previous steps).")
    st.info("ℹ️ You can enter negative numbers in the evaluation table to represent negative impacts.")
    # Use value components as columns
    if "centrality_df" in st.session_state:
        value_components = list(st.session_state.centrality_df.index)
    else:
        value_components = st.session_state.factors  # fallback if not yet calculated
    options = st.session_state.options

    # Prepare or restore the evaluation DataFrame with VC weight as the first row
    if "option_eval_df" not in st.session_state or \
       st.session_state.option_eval_df.shape != (len(options) + 1, len(value_components)):
        # Get VC weights from centrality_df if available, else use zeros
        if "centrality_df" in st.session_state:
            vc_weights = st.session_state.centrality_df["Weighted PageRank Centrality"].reindex(value_components).fillna(0).values
        else:
            vc_weights = np.zeros(len(value_components))
        # Build DataFrame: first row is VC weight, rest are options
        data = np.vstack([vc_weights, np.zeros((len(options), len(value_components)))])
        index = ["VC weight"] + options
        st.session_state.option_eval_df = pd.DataFrame(
            data,
            index=index,
            columns=value_components
        )
    col3, col4 = st.columns(2)
    with col3:
        if st.button("Manual input of impact via Web interface"):
            st.session_state['Optmode'] = "online"

    with col4:
        if st.button("Do it by uploading a CSV file with impacts"):
            st.session_state['Optmode'] = "offline"

    if st.session_state.get('Optmode') == "online":
        st.markdown(
        "<div style='background-color:#ffcccc; color:#b30000; padding:10px; border-radius:5px;'>"
        "The values of the option's impact on VCs must be inputted twice due to an internal error of the app - Apologies, we are working on it."
        "</div>",
        unsafe_allow_html=True
        )
        st.markdown(
        "<div style='background-color:#ffcccc; color:#b30000; padding:10px; border-radius:5px;'>"
        "There is a session timeout of 5 minutes, so if you need more time, please download the intermediate results or work completely offline if you feel you will require more than 5 minutes. "
        "</div>",
        unsafe_allow_html=True
        )
        # Show editable table (lock VC weight row)
        edited_df_new = st.session_state.option_eval_df
        
        edited_df_new = st.data_editor(
            edited_df_new,
            key="option_eval_editor",
            use_container_width=True,
            disabled={"VC weight": {col: True for col in value_components}}
        )
        st.session_state.option_eval_df = edited_df_new
        st.write("You can now use this table for further calculations or export it as needed.")
        st.write("If you would like to download your option's impact table, please click the button below.")
        if st.button("Download option's impact table"):
            # Include the factors as both row and column headers
            eval_template = pd.DataFrame(st.session_state.option_eval_df, index=st.session_state.option_eval_df.index, columns=value_components)
            csv = eval_template.to_csv(index=True)  # Include row headers (factors)
            b64 = base64.b64encode(csv.encode()).decode()  # Encode to base64 for download
            href = f'<a href="data:file/csv;base64,{b64}" download="options_impact_table.csv">Download evaluation table</a>'
            st.markdown(href, unsafe_allow_html=True)
        
    if st.session_state.get('Optmode') == "offline":
            st.write("Download a CSV file containing your options' impact on value components based on selected value components (choices above).")
            if st.button("Download options' impact table template"):
                # Include the factors as both row and column headers
                eval_template = pd.DataFrame(st.session_state.option_eval_df, index=st.session_state.option_eval_df.index, columns=value_components)
                csv = eval_template.to_csv(index=True)  # Include row headers (factors)
                b64 = base64.b64encode(csv.encode()).decode()  # Encode to base64 for download
                href = f'<a href="data:file/csv;base64,{b64}" download="options_impact_table_template.csv">Download options impact table template</a>'
                st.markdown(href, unsafe_allow_html=True)

            st.write("Upload a CSV file containing the options' impact on value components. If you already have a compliant table, please check compliance with what inserted above.")
            uploaded_file = st.file_uploader("Choose a file for options' impact table")
            if uploaded_file is not None:
                try:
                    # Read the CSV file with headers for rows and columns
                    option_eval_df = pd.read_csv(uploaded_file, index_col=0, header=0)  # Adjust delimiter if necessary
                    st.session_state.option_eval_df = option_eval_df
                    # Check if the DataFrame has the correct shape
                    if option_eval_df.shape[0] < 2 or option_eval_df.shape[1] != len(value_components):
                        st.error("❌ Error: The uploaded table must have at least one option and match the number of value components.")
                    else:
                        st.write("✅ Options' impact table uploaded successfully:")
                        st.write(option_eval_df)
                except Exception as e:
                    st.error(f"Error reading the file: {e}")

    

    # Step 5.3: Calculate weighted average for each option
    st.subheader("Step 5.3: Strategic Index Calculation")
    if st.button("Calculate strategic index"):
        st.write("For each option, the weighted average is calculated using the VC weights and your input values according to the impact each options has on each VC.")
        
        edited_df = st.session_state.option_eval_df.copy()
        # Get VC weights from the first row
        vc_weights = edited_df.loc["VC weight"].values
        # Only calculate for options (skip the first row)
        option_scores = edited_df.drop("VC weight", axis=0)
        # Calculate weighted average for each option (negatives allowed)
        weighted_averages = option_scores.apply(
            lambda row: np.average(row.values, weights=vc_weights) if vc_weights.sum() > 0 else 0, axis=1
        )
        weighted_avg_df = pd.DataFrame({
            "Option": weighted_averages.index,
            "Weighted Value": weighted_averages.values
        }).set_index("Option")
        st.session_state.weighted_avg_df = weighted_avg_df

        weighted_avg_df = st.session_state.get('weighted_avg_df', pd.DataFrame())
        st.write(weighted_avg_df)
        st.markdown(get_table_download_link(weighted_avg_df), unsafe_allow_html=True)
        
elif st.session_state.get('authentication_status') is False:
    st.error('Username/password is incorrect')
elif st.session_state.get('authentication_status') is None:
    st.warning('Please enter your username and password')

