# Set CMake version for better configuration execution

# add_subdirectory(gallite)

set(ARRAY_SRC
    "array/array.cpp"
    "array/linalg.cpp"
    "array/optimize.cpp"
    # "array/precond.cpp"      
    )

set(BASIS_SRC
    "basisfunc/basis.cpp"
    "basisfunc/fourier.cpp"
    "basisfunc/prod.cpp"
    )

set(CORE_SRC
    "core/operator.cpp"
    "core/equation.cpp"
    "core/discrepancies.cpp"
    )

set(ROOT_SRC
    "gallite.cpp"
    )

set(SRC ${ARRAY_SRC}
        ${BASIS_SRC}
        ${CORE_SRC}
        ${ROOT_SRC})

target_sources(gallite PUBLIC ${SRC})