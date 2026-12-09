# Set CMake version for better configuration execution

# add_subdirectory(gallite)

set(ARRAY_HDR
    "array/kahan.hpp"  
    "array/array.hpp"
    "array/linalg.hpp"
    "array/optimize.hpp"
    "array/precond.hpp"
    )

set(BASIS_HDR
    "basisfunc/basis.hpp"
    "basisfunc/fourier.hpp"
    "basisfunc/prod.hpp"
    )

set(CORE_HDR
    "core/operator.hpp"
    "core/equation.hpp"
    "core/discrepancies.hpp"
    "core/onfunc.hpp"
    "core/integrate.hpp"
    )

set(PYTHON_HDR
    "pythontools/pyonfunc.hpp"
    "pythontools/pyloaders.hpp"
    "pythontools/pythonmisc.hpp"
    )

set(ROOT_HDR
    "types.hpp"
    "gallite.hpp"
    )

set(HDR ${ARRAY_HDR} 
        ${BASIS_HDR}
        ${CORE_HDR}
        ${PYTHON_HDR}
        ${ROOT_HDR})

target_sources(gallite PUBLIC ${HDR})