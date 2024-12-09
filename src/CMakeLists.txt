# Set CMake version for better configuration execution

# add_subdirectory(gallite)

set(BASE_SRC
    "src/gallite.cpp"
    "src/deq/equation.cpp"
    )

set(BASIS_SRC
    "gallite/basisfunc/fourier.hpp"
    )

set(SRC ${BASE_HDR} ${BASIS_HDR})
    #${LAYER_HDR})# ${MODEL_HDR} ${OPTIMIZER_HDR})

target_sources(${PROJECT_NAME} PUBLIC ${SRC})