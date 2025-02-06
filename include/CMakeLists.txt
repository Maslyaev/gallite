# Set CMake version for better configuration execution

# add_subdirectory(gallite)

set(ARRAY_HDR
    "array/array.hpp"
    "array/linalg.hpp"
    )

set(BASIS_HDR
    "basisfunc/fourier.hpp"
    "basisfunc/fourier.hpp"
    "basisfunc/lagrange.hpp"
    "basisfunc/prod.hpp"
    )

set(CORE_HDR
    "core/equation.hpp"
    "core/operator.hpp"
    "core/equation.hpp"
    )

set(ROOT_HDR
    "gallite.hpp"
    )

set(HDR ${ARRAY_HDR} 
        ${BASIS_HDR}
        ${CORE_HDR}
        ${ROOT_HDR})

target_sources(${PROJECT_NAME} PUBLIC ${HDR})