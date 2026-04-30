import numpy as np

def gaussxw(N):
    """
    Calcula los puntos de muestreo y los pesos para la cuadratura de Gauss-Legendre.

    Ejemplos:
        >>> x, w = gaussxw(2)

    Argumentos:
        N (int): Número de puntos de muestreo.

    Resultrado:
        tuple: Una tupla (x, w) con los puntos y pesos en el intervalo [-1, 1].
    """
    # Obtenemos las raíces (x) y los pesos (w) de los polinomios de Legendre
    x, w = np.polynomial.legendre.leggauss(N)
    return x, w

def gaussxwab(a, b, x, w):
    """
    Escala los puntos y pesos del intervalo [-1, 1] a un intervalo general [a, b].

    Ejemplos:
        >>> x, w = gaussxw(2)
        >>> xp, wp = gaussxwab(0, 1, x, w)

    Argumentos:
        a (float): Límite inferior de la integración.
        b (float): Límite superior de la integración.
        x (array): Puntos en el intervalo [-1, 1].
        w (array): Pesos en el intervalo [-1, 1].

    Resultado:
        tuple: Una tupla (xp, wp) con los puntos y pesos mapeados al intervalo [a, b].
    """
    # Ajustamos los puntos al nuevo intervalo usando la fórmula de traslación
    xp = 0.5 * (b - a) * x + 0.5 * (b + a)
    
    # Escalamos los pesos según el ancho del nuevo intervalo
    wp = 0.5 * (b - a) * w
    return xp, wp

def integrate_sin_x2(N, a=0, b=1):
    """
    Calcula la integral de sin(x^2) desde 'a' hasta 'b' usando cuadratura Gaussiana.

    Ejemplos:
        >>> resultado = integrate_sin_x2(10, 0, 1)

    Argumentos:
        N (int): Orden del polinomio de Legendre (cantidad de puntos).
        a (float): Límite inferior (por defecto 0).
        b (float): Límite superior (por defecto 1).

    Resultado:
        float: El resultado numérico de la integral calculada.
    """
    # 1. Calculamos los puntos y pesos estándar
    x, w = gaussxw(N)
    
    # 2. Los transformamos al intervalo [a, b] solicitado
    xp, wp = gaussxwab(a, b, x, w)
    
    # 3. Calculamos la integral sumando el producto de pesos por la función f(x)
    resultado = np.sum(wp * np.sin(xp**2))
    
    return resultado
