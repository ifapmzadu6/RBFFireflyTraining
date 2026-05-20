#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include "../FireflyProject/Firefly.h"

namespace {

bool nearlyEqual(double lhs, double rhs)
{
    return std::fabs(lhs - rhs) < 1e-12;
}

} // namespace

int main()
{
    const int dim = 2;
    const int rbfCount = 2;

    const std::vector<std::vector<double>> weightsA{{1.0, 2.0}, {3.0, 4.0}};
    const std::vector<std::vector<double>> weightsB{{2.0, 4.0}, {6.0, 8.0}};
    const std::vector<std::vector<double>> centersA{{0.1, 0.2}, {0.3, 0.4}};
    const std::vector<std::vector<double>> centersB{{0.2, 0.4}, {0.6, 0.8}};
    const std::vector<double> spreadsA{0.2, 0.5};
    const std::vector<double> spreadsB{0.7, 0.1};
    const std::vector<double> biasesA{0.1, -0.2};
    const std::vector<double> biasesB{-0.4, 0.3};

    Firefly fireflyA(dim, rbfCount, 1.0, 0.0, 1.0, weightsA, spreadsA, centersA, biasesA);
    Firefly fireflyB(dim, rbfCount, 1.0, 0.0, 1.0, weightsB, spreadsB, centersB, biasesB);

    const double expectedDistance = std::sqrt(31.21);

    assert(nearlyEqual(fireflyA.normToFirefly(fireflyB), expectedDistance));
    assert(nearlyEqual(fireflyB.normToFirefly(fireflyA), expectedDistance));

    std::cout << "Firefly algorithm tests passed" << std::endl;
    return 0;
}
