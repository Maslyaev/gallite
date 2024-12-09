# Set CMake version for better configuration execution

# add_subdirectory(gallite)

set(BASE_HDR
    "gallite.hpp"
    )

set(EQ_HDR
    "deq/equation.hpp")

set(BASIS_HDR
    "basisfunc/fourier.hpp"
    )

set(HDR ${BASE_HDR} 
        ${BASIS_HDR}
        ${EQ_HDR})
    #${LAYER_HDR})# ${MODEL_HDR} ${OPTIMIZER_HDR})

target_sources(${PROJECT_NAME} PUBLIC ${HDR})