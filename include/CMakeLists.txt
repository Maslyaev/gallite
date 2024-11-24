# Set CMake version for better configuration execution

# add_subdirectory(gallite)

set(BASE_HDR
    "gallite.hpp"
    )

set(BASIS_HDR
    "basisfunc/fourier.hpp"
    )

set(HDR ${BASE_HDR} 
        ${BASIS_HDR})
    #${LAYER_HDR})# ${MODEL_HDR} ${OPTIMIZER_HDR})

target_sources(${PROJECT_NAME} PUBLIC ${HDR})