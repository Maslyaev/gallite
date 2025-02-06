# Set CMake version for better configuration execution

# add_subdirectory(gallite)

set(ARRAY_SRC
    "array/array.cpp"
    "array/linalg.cpp"
    )

set(BASIS_SRC
    "basisfunc/fourier.cpp"
    "basisfunc/fourier.cpp"
    "basisfunc/lagrange.cpp"
    "basisfunc/prod.cpp"
    )

set(CORE_SRC
    "core/equation.cpp"
    "core/operator.cpp"
    "core/equation.cpp"
    )

set(ROOT_SRC
    "gallite.cpp"
    )

set(SRC ${ARRAY_SRC} ${BASIS_HDR} ${CORE_SRC} ${ROOT_SRC})

target_sources(${PROJECT_NAME} PUBLIC ${SRC})