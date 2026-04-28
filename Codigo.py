import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import random

# ─────────────────────────────────────────
# 1. GENERAR GRAFO ARBITRARIO G = (V, E)
# ─────────────────────────────────────────
def generar_grafo(num_nodos=8, semilla=42):
    random.seed(semilla)
    G = nx.Graph()
    nodos = list(range(num_nodos))
    G.add_nodes_from(nodos)

    # Cadena para garantizar conectividad
    for i in range(num_nodos - 1):
        G.add_edge(i, i + 1)

    # Aristas extra aleatorias
    for _ in range(num_nodos):
        u = random.randint(0, num_nodos - 1)
        v = random.randint(0, num_nodos - 1)
        if u != v and not G.has_edge(u, v):
            G.add_edge(u, v)

    return G


# ─────────────────────────────────────────
# 2. ÁRBOL DE EXPANSIÓN (PRIM)
# ─────────────────────────────────────────
def prim(G, raiz=0):
    T = nx.minimum_spanning_tree(G, algorithm='prim')
    T_dirigido = nx.bfs_tree(T, raiz)
    return T, T_dirigido


# ─────────────────────────────────────────
# 3. RECORRIDO PRE-ORDEN
# ─────────────────────────────────────────
def preorden(T_dirigido, nodo, resultado=None):
    if resultado is None:
        resultado = []
    resultado.append(nodo)
    for hijo in sorted(T_dirigido.successors(nodo)):
        preorden(T_dirigido, hijo, resultado)
    return resultado


# ─────────────────────────────────────────
# POSICIONES JERÁRQUICAS PARA EL ÁRBOL
# ─────────────────────────────────────────
def posiciones_arbol(T_dirigido, raiz):
    niveles = {}

    def asignar_nivel(nodo, nivel):
        niveles[nodo] = nivel
        for hijo in T_dirigido.successors(nodo):
            asignar_nivel(hijo, nivel + 1)

    asignar_nivel(raiz, 0)
    max_nivel = max(niveles.values()) if niveles else 0

    nodos_por_nivel = {}
    for n, lvl in niveles.items():
        nodos_por_nivel.setdefault(lvl, []).append(n)

    pos = {}
    for lvl, nodos in nodos_por_nivel.items():
        total = len(nodos)
        for i, nodo in enumerate(nodos):
            x = (i - (total - 1) / 2) * 2.0
            y = -lvl * 1.5
            pos[nodo] = (x, y)

    return pos


# ─────────────────────────────────────────
# CALCULAR DISTANCIA (NIVEL) A LA RAÍZ
# ─────────────────────────────────────────
def calcular_distancias(T_dirigido, raiz):
    """Devuelve dict {nodo: distancia_a_raiz}."""
    return nx.single_source_shortest_path_length(T_dirigido, raiz)


# ─────────────────────────────────────────
# VISUALIZACIÓN
# ─────────────────────────────────────────
def dibujar(G, T, T_dirigido, raiz, orden_pre, pos_G, pos_T, nodo_seleccionado=None):
    fig, axes = plt.subplots(1, 2, figsize=(16, 8))
    fig.patch.set_facecolor('#1e1e2e')
    for ax in axes:
        ax.set_facecolor('#1e1e2e')

    # Calcular distancias desde la raíz
    distancias = calcular_distancias(T_dirigido, raiz)
    max_dist = max(distancias.values()) if distancias else 1

    # Paleta de colores por nivel (azul claro → morado → rosa)
    cmap = cm.get_cmap('plasma')
    def color_por_nivel(nodo):
        if nodo == nodo_seleccionado:
            return '#50fa7b'
        dist = distancias.get(nodo, 0)
        return mcolors.to_hex(cmap(0.15 + 0.7 * dist / max(max_dist, 1)))

    # ── Panel izquierdo: Grafo G ──────────────────────
    ax1 = axes[0]
    ax1.set_title("Grafo G  (color = distancia a raíz)", color='white', fontsize=13, pad=10)

    aristas_T = set(map(frozenset, T.edges()))
    aristas_normales = [(u, v) for u, v in G.edges() if frozenset([u, v]) not in aristas_T]
    aristas_mst      = [(u, v) for u, v in G.edges() if frozenset([u, v]) in aristas_T]

    colores_G = [color_por_nivel(n) for n in G.nodes()]

    nx.draw_networkx_nodes(G, pos_G, ax=ax1, node_color=colores_G, node_size=700)
    nx.draw_networkx_edges(G, pos_G, edgelist=aristas_normales, ax=ax1,
                           edge_color='#555577', width=1.5, alpha=0.5, arrows=False)
    nx.draw_networkx_edges(G, pos_G, edgelist=aristas_mst, ax=ax1,
                           edge_color='#f5a623', width=3, arrows=False)

    # Etiqueta: número de nodo + distancia
    for nodo, (x, y) in pos_G.items():
        dist = distancias.get(nodo, '?')
        ax1.text(x, y + 0.04, str(nodo),
                 ha='center', va='center', fontsize=10, fontweight='bold', color='white')
        ax1.text(x, y - 0.09, f"d={dist}",
                 ha='center', va='center', fontsize=7, color='#ffdd57')

    # Colorbar lateral
    sm = cm.ScalarMappable(cmap=cmap,
                           norm=mcolors.Normalize(vmin=0, vmax=max_dist))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax1, fraction=0.03, pad=0.02)
    cbar.set_label('Distancia a raíz', color='white', fontsize=9)
    cbar.ax.yaxis.set_tick_params(color='white')
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color='white', fontsize=8)

    ax1.legend(
        handles=[mpatches.Patch(color='#50fa7b', label='Nodo seleccionado')],
        loc='lower left', facecolor='#2a2a3e', labelcolor='white', fontsize=8
    )
    ax1.axis('off')

    # ── Panel derecho: Árbol T ────────────────────────
    ax2 = axes[1]
    ax2.set_title(f"Árbol de expansión T  (raíz = {raiz})\nPre-orden: {orden_pre}",
                  color='white', fontsize=12, pad=10)

    colores_T = [color_por_nivel(n) for n in T_dirigido.nodes()]

    nx.draw_networkx_nodes(T_dirigido, pos_T, ax=ax2, node_color=colores_T, node_size=750)
    nx.draw_networkx_edges(T_dirigido, pos_T, ax=ax2,
                           edge_color='#ff79c6', width=2,
                           arrows=True, arrowsize=15,
                           min_source_margin=22, min_target_margin=22)

    # Etiqueta: número de nodo + distancia
    for nodo, (x, y) in pos_T.items():
        dist = distancias.get(nodo, '?')
        ax2.text(x, y + 0.06, str(nodo),
                 ha='center', va='center', fontsize=11, fontweight='bold', color='white')
        ax2.text(x, y - 0.12, f"d={dist}",
                 ha='center', va='center', fontsize=8, color='#ffdd57')

    ax2.axis('off')

    plt.tight_layout()
    return fig


# ─────────────────────────────────────────
# MENÚ INTERACTIVO
# ─────────────────────────────────────────
def menu_interactivo(G, T, T_dirigido, raiz, pos_G, pos_T):
    orden_pre = preorden(T_dirigido, raiz)
    nodo_seleccionado = None

    print("\n" + "="*50)
    print("   MENÚ INTERACTIVO — Árbol de Expansión")
    print("="*50)

    while True:
        print(f"\n  Raíz actual        : {raiz}")
        print(f"  Nodos del árbol    : {sorted(T_dirigido.nodes())}")
        print(f"  Recorrido pre-orden: {orden_pre}")
        print(f"  Nodo seleccionado  : {nodo_seleccionado}")
        print("\n  Opciones:")
        print("  [1] Ver grafo y árbol")
        print("  [2] Seleccionar un nodo")
        print("  [3] Mover nodo seleccionado (cambiar posición visual)")
        print("  [4] Cambiar raíz del árbol")
        print("  [5] Regenerar grafo aleatorio")
        print("  [6] Mostrar pre-orden paso a paso")
        print("  [0] Salir")

        opcion = input("\n  Elige una opción: ").strip()

        if opcion == "1":
            fig = dibujar(G, T, T_dirigido, raiz, orden_pre, pos_G, pos_T, nodo_seleccionado)
            plt.show()

        elif opcion == "2":
            try:
                n = int(input(f"  Escribe el número del nodo {sorted(T_dirigido.nodes())}: "))
                if n in T_dirigido.nodes():
                    nodo_seleccionado = n
                    print(f"  ✓ Nodo {n} seleccionado.")
                else:
                    print("  ✗ Ese nodo no existe en el árbol.")
            except ValueError:
                print("  ✗ Entrada inválida.")

        elif opcion == "3":
            if nodo_seleccionado is None:
                print("  ✗ Primero selecciona un nodo (opción 2).")
            else:
                try:
                    x = float(input(f"  Nueva posición X del nodo {nodo_seleccionado}: "))
                    y = float(input(f"  Nueva posición Y del nodo {nodo_seleccionado}: "))
                    pos_G[nodo_seleccionado] = (x, y)
                    if nodo_seleccionado in pos_T:
                        pos_T[nodo_seleccionado] = (x, y)
                    print(f"  ✓ Nodo {nodo_seleccionado} movido a ({x}, {y}).")
                    fig = dibujar(G, T, T_dirigido, raiz, orden_pre, pos_G, pos_T, nodo_seleccionado)
                    plt.show()
                except ValueError:
                    print("  ✗ Entrada inválida.")

        elif opcion == "4":
            try:
                nueva_raiz = int(input(f"  Nueva raíz {sorted(T_dirigido.nodes())}: "))
                if nueva_raiz in T_dirigido.nodes():
                    raiz = nueva_raiz
                    T_dirigido = nx.bfs_tree(T, raiz)
                    pos_T = posiciones_arbol(T_dirigido, raiz)
                    orden_pre = preorden(T_dirigido, raiz)
                    print(f"  ✓ Raíz cambiada a {raiz}. Nuevo pre-orden: {orden_pre}")
                else:
                    print("  ✗ Ese nodo no existe.")
            except ValueError:
                print("  ✗ Entrada inválida.")

        elif opcion == "5":
            try:
                num = int(input("  ¿Cuántos nodos? (2-20): "))
                num = max(2, min(20, num))
            except ValueError:
                num = 8
            semilla = random.randint(0, 9999)
            G = generar_grafo(num, semilla)
            raiz = 0
            T, T_dirigido = prim(G, raiz)
            pos_G = nx.spring_layout(G, seed=semilla)
            pos_T = posiciones_arbol(T_dirigido, raiz)
            orden_pre = preorden(T_dirigido, raiz)
            nodo_seleccionado = None
            print(f"  ✓ Grafo regenerado con {num} nodos.")

        elif opcion == "6":
            print(f"\n  Pre-orden desde raíz {raiz}:")
            for i, nodo in enumerate(orden_pre):
                print(f"    Paso {i+1}: visitar nodo {nodo}")

        elif opcion == "0":
            print("\n  ¡Hasta luego!\n")
            break
        else:
            print("  ✗ Opción no válida.")


# ─────────────────────────────────────────
# PUNTO DE ENTRADA
# ─────────────────────────────────────────
if __name__ == "__main__":
    print("Generando grafo...")
    G = generar_grafo(num_nodos=8, semilla=42)

    raiz = 0
    print(f"Ejecutando Prim desde raíz = {raiz}...")
    T, T_dirigido = prim(G, raiz)

    print("Calculando pre-orden...")
    orden_pre = preorden(T_dirigido, raiz)
    print(f"Pre-orden: {orden_pre}")

    pos_G = nx.spring_layout(G, seed=42)
    pos_T = posiciones_arbol(T_dirigido, raiz)

    fig = dibujar(G, T, T_dirigido, raiz, orden_pre, pos_G, pos_T)
    plt.show()

    menu_interactivo(G, T, T_dirigido, raiz, pos_G, pos_T)
